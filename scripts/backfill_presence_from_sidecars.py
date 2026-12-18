"""Seed location history (heatmaps and paths) from the clip sidecars already on disk.

    docker exec -w /project purrview_mono_dev python scripts/backfill_presence_from_sidecars.py --dry-run
    docker exec -w /project purrview_mono_dev python scripts/backfill_presence_from_sidecars.py

Live recording sees every analysed frame; clips only cover event windows, so this is
**partial** history — where subjects were while something was being recorded — and only
as far back as clip retention reaches.

Per camera:

* One frame per clip is run through the same move detector the watcher uses. Only clips
  after the camera's **last detected move** are used, so the backfilled map lines up with
  the view the camera has now.
* The data is tagged with the camera's current position when that position's reference
  frame matches the newest clip; otherwise it is left untagged and the Activity view shows
  it as an unverified position. Run this **after** the watcher has been running on this
  code for a few minutes, so the current positions exist.
* Frames shared by overlapping clips (pre-roll) are counted once.

Labels come from the watch profiles' "Location history" selection unless `--label` is given.
Writes go through db_server's `/api/presence/record`, so it must be up. Not idempotent:
running it twice counts the clips twice.
"""

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from apps import DB_DIR  # noqa: E402
from apps.helpers.presence import codec  # noqa: E402
from apps.helpers.presence.accumulator import PresenceAccumulator, TrackSighting  # noqa: E402
from apps.helpers.presence.cameraPose import PoseMonitor, classify_regime, compare, signature  # noqa: E402
from apps.helpers.recordings.detectionTrack import OVERLAY_SUFFIX  # noqa: E402
from apps.helpers.timeUtils import parse_iso_utc  # noqa: E402

#: The most one sidecar frame may stand for; sidecars sample at the analysis cadence.
MAX_WEIGHT_S = 2.0


def _db() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{Path(DB_DIR) / 'db.sqlite'}?mode=ro", uri=True)


def _opted_labels(db: sqlite3.Connection, explicit: List[str]) -> Set[str]:
    names = {name: uuid for uuid, name in db.execute("SELECT uuid, name FROM labels")}
    parents = defaultdict(list)
    for uuid, parent in db.execute("SELECT uuid, parent_uuid FROM labels"):
        parents[parent].append(uuid)

    def with_descendants(roots: Set[str]) -> Set[str]:
        out, stack = set(roots), list(roots)
        while stack:
            for child in parents.get(stack.pop(), []):
                if child not in out:
                    out.add(child)
                    stack.append(child)
        return out

    if explicit:
        return with_descendants({names.get(x, x) for x in explicit})
    labels: Set[str] = set()
    for raw, include in db.execute(
        "SELECT heatmap_label_uuids_json, heatmap_include_descendants FROM watch_profiles WHERE enabled"
    ):
        roots = set(json.loads(raw or "[]"))
        labels |= with_descendants(roots) if include else roots
    return labels


def _clips(db: sqlite3.Connection) -> Dict[str, List[Tuple[float, Path, Path]]]:
    rows = db.execute(
        "SELECT source_uuid, started_at, file_path, overlay_path FROM recordings "
        "WHERE kind = 'clip' AND file_path IS NOT NULL AND source_uuid IS NOT NULL ORDER BY started_at"
    ).fetchall()
    out: Dict[str, List[Tuple[float, Path, Path]]] = defaultdict(list)
    for source, started, file_path, overlay_path in rows:
        clip = Path(file_path)
        sidecar = Path(overlay_path) if overlay_path else Path(file_path + OVERLAY_SUFFIX)
        if clip.is_file() and sidecar.is_file():
            out[source].append((parse_iso_utc(started).timestamp(), clip, sidecar))
    return out


def _frame(clip: Path) -> Optional[np.ndarray]:
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            "1",
            "-i",
            str(clip),
            "-frames:v",
            "1",
            "-vf",
            "scale=640:-2",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None


def _last_move(clips: List[Tuple[float, Path, Path]]) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Wallclock of the last detected move (None if none), and the newest usable frame."""
    monitor = PoseMonitor()
    last_move = None
    newest = None
    for started, clip, _ in clips:
        frame = _frame(clip)
        if frame is None:
            continue
        newest = frame
        decision = monitor.evaluate(started, frame)
        if decision is None:
            continue
        if decision.kind == "initial":
            monitor.pose_uuid = "history"
        elif decision.kind == "moved":
            last_move = decision.started_at
    return last_move, newest


def _wall_time(doc: dict, t: float) -> Optional[float]:
    segments = doc.get("segments")
    if segments:
        for seg in segments:
            offset, duration = float(seg["videoOffsetS"]), float(seg["durationS"])
            if offset <= t <= offset + duration:
                return parse_iso_utc(seg["wallStart"]).timestamp() + (t - offset)
        return None
    return parse_iso_utc(doc["startedAt"]).timestamp() + t


def _frames(clips, since: Optional[float], labels: Set[str]):
    """Sorted, de-duplicated `(wall, [(track_id, label, x, y)])` from every sidecar."""
    seen: Set[Tuple[int, int]] = set()
    by_time: Dict[float, List[Tuple[int, str, float, float]]] = defaultdict(list)
    for started, _, sidecar in clips:
        if since is not None and started < since:
            continue
        try:
            doc = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
        for frame in doc.get("frames") or []:
            wall = _wall_time(doc, float(frame.get("t", 0.0)))
            if wall is None or (since is not None and wall < since):
                continue
            for tr in frame.get("tracks") or []:
                label = tr.get("labelUuid")
                track_id = tr.get("id")
                if not label or track_id is None:
                    continue
                key = (int(track_id), int(round(wall * 2)))
                if key in seen:
                    continue
                seen.add(key)
                x = float(tr["x"]) + float(tr["w"]) / 2.0
                y = float(tr["y"]) + float(tr["h"])
                by_time[round(wall, 2)].append((int(track_id), label, x, y))
    return sorted(by_time.items())


def _current_pose(api, source: str, newest: Optional[np.ndarray]) -> str:
    try:
        pose = api.get_current_camera_pose(source).pose
    except Exception:
        return ""
    if pose is None or newest is None:
        return ""
    regime = classify_regime(newest)
    if not any(r.regime == regime for r in (pose.refs or [])):
        return ""
    raw = api.get_camera_pose_ref_without_preload_content(pose.uuid, regime=regime).read()
    ref = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if ref is None:
        return ""
    return pose.uuid if compare(signature(ref), signature(newest)).outcome == "same" else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--label", action="append", default=[], help="label name or uuid (repeatable)")
    args = parser.parse_args()

    db = _db()
    labels = _opted_labels(db, args.label)
    if not labels:
        print("No labels to backfill: pick some under a watcher's Location history, or pass --label.")
        return 1
    names = dict(db.execute("SELECT uuid, name FROM sources"))
    clips_by_source = _clips(db)
    db.close()

    from db_client import ApiClient, Configuration
    from db_client.api.presence_api import PresenceApi
    from db_client.models.heatmap_bucket_write import HeatmapBucketWrite
    from db_client.models.presence_path_write import PresencePathWrite
    from db_client.models.record_presence_request import RecordPresenceRequest

    from apps import APPS, APPS_CONFIG

    cfg = APPS_CONFIG[APPS.DB_SERVER]
    api = PresenceApi(ApiClient(Configuration(host=f"http://{cfg.host}:{cfg.port}")))

    totals = {"buckets": 0, "paths": 0}
    for source, clips in sorted(clips_by_source.items(), key=lambda kv: names.get(kv[0], "")):
        name = names.get(source, source)
        last_move, newest = _last_move(clips)
        pose = _current_pose(api, source, newest)
        frames = _frames(clips, last_move, labels)
        acc = PresenceAccumulator(labels, pose_uuid=pose)
        previous_ids: Set[int] = set()
        previous_at = None
        for wall, tracks in frames:
            weight = MAX_WEIGHT_S if previous_at is None else min(MAX_WEIGHT_S, wall - previous_at)
            ids = {t[0] for t in tracks}
            # A gap longer than a track could coast ends every open track.
            ended = previous_ids - ids if previous_at is None or wall - previous_at < 10 else previous_ids
            acc.observe_tracks(wall, weight, [TrackSighting(*t) for t in tracks], ended)
            previous_ids, previous_at = ids, wall
        buckets, paths = acc.drain(previous_at or 0.0, final=True)
        seconds = sum(b.total_s for b in buckets)
        moved = (
            f"moved ~{datetime.fromtimestamp(last_move, timezone.utc):%Y-%m-%d %H:%M} UTC, history from then"
            if last_move
            else "no move found"
        )
        tag = "current position" if pose else "unverified position"
        print(f"{name}: {len(clips)} clip(s), {moved}; {seconds / 3600:.2f} h, {len(paths)} path(s) → {tag}")
        if args.dry_run:
            totals["buckets"] += len(buckets)
            totals["paths"] += len(paths)
            continue
        if not buckets and not paths:
            continue
        request = RecordPresenceRequest(
            buckets=[
                HeatmapBucketWrite(
                    source_uuid=source,
                    label_uuid=b.label_uuid,
                    pose_uuid=b.pose_uuid,
                    bucket_start=datetime.fromtimestamp(b.bucket_start, timezone.utc),
                    bucket_s=codec.HOURLY_BUCKET_S,
                    total_s=round(b.total_s, 2),
                    grid_b64=codec.b64(codec.encode_grid(b.grid)),
                )
                for b in buckets
            ],
            paths=[
                PresencePathWrite(
                    source_uuid=source,
                    label_uuid=p.label_uuid,
                    pose_uuid=p.pose_uuid,
                    started_at=datetime.fromtimestamp(p.started_at, timezone.utc),
                    ended_at=datetime.fromtimestamp(p.ended_at, timezone.utc),
                    points_b64=codec.b64(codec.encode_points(p.points)),
                )
                for p in paths
            ],
        )
        resp = api.record_presence(request)
        if resp.status != "success":
            print(f"  write failed: {resp.message}")
            continue
        totals["buckets"] += resp.written_buckets or 0
        totals["paths"] += resp.written_paths or 0
    print(
        f"{'Would write' if args.dry_run else 'Wrote'}: {totals['buckets']} heatmap bucket(s), {totals['paths']} path(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
