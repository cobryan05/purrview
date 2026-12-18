"""The watcher's side of presence history: heatmaps, paths and camera-move detection.

Fed once per analysed frame (`note_frame`, cheap and synchronous) and serviced from the
watcher's main loop (`service`), which starts background tasks for the I/O — flushing
to db_server, loading and checking camera poses, and re-reading the profile's opt-in
list so a subject can be opted in without restarting the watcher.

Like the event recorder, nothing here may raise into the watch loop: failures are
counted and logged. Losing a few minutes of heatmap is far cheaper than a watcher that
stops watching.
"""

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from db_client.api.labels_api import LabelsApi
from db_client.api.presence_api import PresenceApi
from db_client.api.watch_profiles_api import WatchProfilesApi

from apps.helpers.consts import JsonValues
from apps.helpers.labelHelper import build_label_ancestry_map
from apps.helpers.presence import codec
from apps.helpers.presence.accumulator import PresenceAccumulator, TrackSighting
from apps.helpers.presence.cameraPose import PoseDecision, PoseMonitor, signature
from apps.helpers.watch.rules import descendants_of

logger = logging.getLogger(__name__)

FLUSH_INTERVAL_S = 300.0
CONFIG_REFRESH_S = 300.0
#: The most time one snapshot sighting may stand for. Ring cameras idle at 30–90 s.
SNAPSHOT_WEIGHT_CAP_S = 120.0
#: Writes that failed are retried on the next flush, up to this many rows.
MAX_UNSENT = 20000
#: Seconds before a camera whose pose could not be loaded is tried again.
LOAD_RETRY_S = 60.0
REF_JPEG_QUALITY = 80


def _models() -> Dict[str, Any]:
    """Generated request models, imported at call time — see `_payload_models` in the event recorder."""
    from db_client.models.heatmap_bucket_write import HeatmapBucketWrite
    from db_client.models.open_camera_pose_request import OpenCameraPoseRequest
    from db_client.models.pose_ref_payload import PoseRefPayload
    from db_client.models.presence_path_write import PresencePathWrite
    from db_client.models.record_presence_request import RecordPresenceRequest

    return {
        "bucket": HeatmapBucketWrite,
        "path": PresencePathWrite,
        "record": RecordPresenceRequest,
        "open": OpenCameraPoseRequest,
        "ref": PoseRefPayload,
    }


def _utc(epoch_s: float) -> datetime:
    return datetime.fromtimestamp(epoch_s, timezone.utc)


def opted_labels(label_uuids: List[str], include_descendants: bool, ancestry: Dict[str, Any]) -> Set[str]:
    labels = {u for u in (label_uuids or []) if u}
    if include_descendants:
        for uuid in list(labels):
            labels.update(descendants_of(uuid, ancestry))
    return labels


class PresenceRecorder:
    def __init__(
        self,
        profile: Any,
        api_client_factory: Callable[[], Any],
        ancestry: Dict[str, Any],
        log: Callable[[str], None] = lambda _msg: None,
    ) -> None:
        self._profile_uuid = profile.uuid
        self._api_client_factory = api_client_factory
        self._log = log
        self._labels: Set[str] = set()
        self._accumulators: Dict[str, PresenceAccumulator] = {}
        self._monitors: Dict[str, PoseMonitor] = {}
        #: source -> (pose uuid, {regime: captured_at iso}) as last loaded from the DB.
        self._pose_versions: Dict[str, Tuple[Optional[str], Dict[str, str]]] = {}
        self._loaded: Set[str] = set()
        self._busy: Set[str] = set()
        #: source -> wallclock before which a failed pose load is not retried.
        self._load_retry_at: Dict[str, float] = {}
        self._tasks: Set[asyncio.Task] = set()
        self._io_lock = asyncio.Lock()
        self._unsent: Tuple[List[Any], List[Any]] = ([], [])
        self._last_flush = time.time()
        self._last_config = time.time()
        self.failures = 0
        self.flushed_buckets = 0
        self.flushed_paths = 0
        self.moves_detected = 0
        self.configure(profile, ancestry)

    # configuration

    @property
    def enabled(self) -> bool:
        return bool(self._labels)

    def configure(self, profile: Any, ancestry: Dict[str, Any]) -> None:
        labels = opted_labels(
            list(getattr(profile, "heatmap_label_uuids_json", None) or []),
            bool(getattr(profile, "heatmap_include_descendants", True)),
            ancestry,
        )
        if labels != self._labels:
            if labels:
                self._log(f"Recording location history for {len(labels)} label(s)")
            elif self._labels:
                self._log("Location history switched off")
        self._labels = labels
        for acc in self._accumulators.values():
            acc.set_labels(labels)

    # per frame

    def note_frame(self, pipeline: Any, wall_at: float) -> None:
        """Fold one analysed frame into this camera's accumulator. Synchronous and cheap."""
        if not self.enabled:
            return
        try:
            self._note_frame(pipeline, wall_at)
        except Exception:
            self.failures += 1
            logger.exception("Presence history: could not note a frame for %s", pipeline.source_uuid)

    def _note_frame(self, pipeline: Any, wall_at: float) -> None:
        source = pipeline.source_uuid
        acc = self._accumulators.get(source)
        if acc is None:
            pose = self._monitors.get(source)
            acc = self._accumulators[source] = PresenceAccumulator(
                self._labels, pose_uuid=(pose.pose_uuid if pose else None) or ""
            )
        width = float(getattr(pipeline.engine, "frame_width", 0) or 0)
        height = float(getattr(pipeline.engine, "frame_height", 0) or 0)
        if width <= 0 or height <= 0:
            return
        interval = float(getattr(pipeline, "frame_interval_s", 1.0) or 1.0)
        gap = float(getattr(pipeline, "_last_analysis_gap_s", 0.0) or interval)

        def foot(bbox: Any) -> Tuple[float, float]:
            x1, y1, x2, y2 = bbox
            return ((x1 + x2) / 2.0 / width, y2 / height)

        ended = list(pipeline.dead_track_ids)
        if pipeline.presence_mode() == "tracks":
            sightings = []
            for track in pipeline.tracks:
                if not track.confirmed or not track.label_uuid:
                    continue
                x, y = foot(track.bbox)
                sightings.append(TrackSighting(track.track_id, track.label_uuid, x, y, track.matched_this_update))
            tentative = []
            all_tracks = getattr(pipeline.tracker, "all_tracks", None)
            for track in all_tracks() if all_tracks else []:
                label = track.label_uuid or track.observed_label_uuid
                if track.confirmed or not label:
                    continue
                x, y = foot(track.bbox)
                tentative.append(TrackSighting(track.track_id, label, x, y, track.matched_this_update))
            acc.observe_tracks(wall_at, min(gap, max(2.0 * interval, 2.0)), sightings, ended, tentative)
            return
        acc.observe_tracks(wall_at, 0.0, [], ended)
        floor = getattr(pipeline.tracker, "track_thresh", None)
        floor = 0.5 if floor is None else float(floor)
        snapshot = [
            (d.label_uuid, *foot(d.bbox)) for d in pipeline.detections if d.label_uuid and d.confidence >= floor
        ]
        if snapshot:
            acc.observe_snapshot(wall_at, min(gap, SNAPSHOT_WEIGHT_CAP_S), snapshot)

    # main-loop servicing

    def service(self, pipelines: List[Any], wall_now: float, watching: Callable[[Any], bool]) -> None:
        """Start whatever background work is due. Never awaits; never raises."""
        try:
            if wall_now - self._last_config >= CONFIG_REFRESH_S:
                self._last_config = wall_now
                self._spawn(self._refresh_config())
            if not self.enabled:
                return
            if wall_now - self._last_flush >= FLUSH_INTERVAL_S:
                self._last_flush = wall_now
                self._spawn(self.flush())
            for pipeline in pipelines:
                source = pipeline.source_uuid
                if not source or source in self._busy or not watching(pipeline):
                    continue
                if source not in self._loaded:
                    if wall_now < self._load_retry_at.get(source, 0.0):
                        continue
                    self._busy.add(source)
                    self._spawn(self._load_pose(source), source)
                    continue
                frame = getattr(pipeline, "last_frame", None)
                if frame is None or not self._monitors[source].due(wall_now):
                    continue
                self._busy.add(source)
                self._spawn(self._check_pose(source, frame.copy(), wall_now), source)
        except Exception:
            self.failures += 1
            logger.exception("Presence history: service pass failed")

    def _spawn(self, coro: Any, source: Optional[str] = None) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            if source is not None:
                self._busy.discard(source)
            if not t.cancelled() and t.exception() is not None:
                self.failures += 1
                logger.warning("Presence history task failed: %s", t.exception())

        task.add_done_callback(_done)

    async def close(self) -> None:
        """Wait for in-flight work, then write everything still held, closing open paths."""
        for task in list(self._tasks):
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=10)
            except Exception:
                pass
        if self._accumulators:
            await self.flush(final=True)

    # flushing

    async def flush(self, final: bool = False) -> None:
        async with self._io_lock:
            await self._flush_locked(final)

    async def _flush_locked(self, final: bool = False) -> None:
        m = _models()
        now = time.time()
        buckets, paths = list(self._unsent[0]), list(self._unsent[1])
        for source, acc in self._accumulators.items():
            drained_buckets, drained_paths = acc.drain(now, final=final)
            for b in drained_buckets:
                buckets.append(
                    m["bucket"](
                        source_uuid=source,
                        label_uuid=b.label_uuid,
                        pose_uuid=b.pose_uuid,
                        bucket_start=_utc(b.bucket_start),
                        bucket_s=codec.HOURLY_BUCKET_S,
                        total_s=round(b.total_s, 2),
                        grid_b64=codec.b64(codec.encode_grid(b.grid)),
                    )
                )
            for p in drained_paths:
                paths.append(
                    m["path"](
                        source_uuid=source,
                        label_uuid=p.label_uuid,
                        pose_uuid=p.pose_uuid,
                        started_at=_utc(p.started_at),
                        ended_at=_utc(p.ended_at),
                        points_b64=codec.b64(codec.encode_points(p.points)),
                    )
                )
        if not buckets and not paths:
            return
        try:
            api = PresenceApi(self._api_client_factory())
            resp = await asyncio.to_thread(api.record_presence, m["record"](buckets=buckets, paths=paths))
            if resp.status != JsonValues.SUCCESS:
                raise RuntimeError(resp.message or "db refused presence history")
            self._unsent = ([], [])
            self.flushed_buckets += resp.written_buckets or 0
            self.flushed_paths += resp.written_paths or 0
        except Exception as e:
            self.failures += 1
            self._unsent = (buckets[-MAX_UNSENT:], paths[-MAX_UNSENT:])
            logger.warning("Presence history: flush failed, will retry (%s)", e)

    # configuration refresh

    async def _refresh_config(self) -> None:
        client = self._api_client_factory()
        resp = await asyncio.to_thread(WatchProfilesApi(client).get_watch_profile, self._profile_uuid)
        if resp.status != JsonValues.SUCCESS or resp.profile is None:
            return
        ancestry = await build_label_ancestry_map(LabelsApi(client))
        self.configure(resp.profile, ancestry)
        # A dismissed move or a pose opened by another watcher changes the current pose
        # under us; re-read it on the next service pass.
        for source in list(self._loaded):
            current = await asyncio.to_thread(PresenceApi(client).get_current_camera_pose, source)
            pose = current.pose if current.status == JsonValues.SUCCESS else None
            if self._version_of(pose) != self._pose_versions.get(source):
                self._loaded.discard(source)

    # camera poses

    @staticmethod
    def _version_of(pose: Any) -> Tuple[Optional[str], Dict[str, str]]:
        if pose is None:
            return (None, {})
        return (pose.uuid, {r.regime: str(r.captured_at) for r in (pose.refs or [])})

    async def _load_pose(self, source: str) -> None:
        try:
            await self._load_pose_once(source)
        except Exception:
            self._load_retry_at[source] = time.time() + LOAD_RETRY_S
            raise

    async def _load_pose_once(self, source: str) -> None:
        api = PresenceApi(self._api_client_factory())
        resp = await asyncio.to_thread(api.get_current_camera_pose, source)
        if resp.status != JsonValues.SUCCESS:
            raise RuntimeError(resp.message or "could not read camera position")
        pose = resp.pose
        refs = {}
        for ref in (pose.refs or []) if pose is not None else []:
            raw = await asyncio.to_thread(
                lambda r=ref: api.get_camera_pose_ref_without_preload_content(pose.uuid, regime=r.regime).read()
            )
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                sig = await asyncio.to_thread(signature, image)
                refs[ref.regime] = (sig, ref.captured_at.timestamp())
        monitor = self._monitors.setdefault(source, PoseMonitor())
        monitor.adopt_pose(pose.uuid if pose else None, refs)
        self._pose_versions[source] = self._version_of(pose)
        acc = self._accumulators.get(source)
        if acc is not None and pose is not None:
            # Anything held before the first load has no pose and belongs to this one.
            acc.set_pose(pose.uuid, 0.0 if not acc.pose_uuid else time.time())
        self._load_retry_at.pop(source, None)
        self._loaded.add(source)

    async def _check_pose(self, source: str, frame: np.ndarray, wall_now: float) -> None:
        try:
            await self._check_pose_once(source, frame, wall_now)
        except Exception:
            # The monitor adopted this frame as a reference before the write; reload what
            # the DB actually holds so a failed move or ref write is re-decided.
            self._loaded.discard(source)
            raise

    async def _check_pose_once(self, source: str, frame: np.ndarray, wall_now: float) -> None:
        monitor = self._monitors[source]
        decision: Optional[PoseDecision] = await asyncio.to_thread(monitor.evaluate, wall_now, frame)
        if decision is None:
            return
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, REF_JPEG_QUALITY])
        if not ok:
            return
        m = _models()
        height, width = frame.shape[:2]
        ref = m["ref"](
            regime=decision.regime,
            jpeg_b64=codec.b64(encoded.tobytes()),
            width=width,
            height=height,
            captured_at=_utc(wall_now),
        )
        api = PresenceApi(self._api_client_factory())
        if decision.kind in ("initial", "moved"):
            detection = {"reason": decision.kind}
            if decision.comparison is not None:
                detection.update(decision.comparison.as_detection())
            async with self._io_lock:
                # Everything held for the old position is written first, so the server's
                # re-tagging of data since the move covers it. An initial pose has no old
                # position: what is held is re-tagged locally instead.
                if decision.kind == "moved":
                    await self._flush_locked()
                resp = await asyncio.to_thread(
                    api.open_camera_pose,
                    m["open"](source_uuid=source, started_at=_utc(decision.started_at), detection=detection, ref=ref),
                )
                if resp.status != JsonValues.SUCCESS or resp.pose is None:
                    raise RuntimeError(resp.message or "could not open camera position")
                monitor.pose_uuid = resp.pose.uuid
                self._pose_versions[source] = self._version_of(resp.pose)
                acc = self._accumulators.get(source)
                if acc is not None:
                    acc.set_pose(resp.pose.uuid, decision.started_at if decision.kind == "moved" else 0.0)
            if decision.kind == "moved":
                self.moves_detected += 1
                self._log(f"Camera {source} appears to have moved; heatmaps start a new position from here")
            return
        if monitor.pose_uuid is None:
            return
        resp = await asyncio.to_thread(api.put_camera_pose_ref, monitor.pose_uuid, ref)
        if resp.status != JsonValues.SUCCESS:
            raise RuntimeError(resp.message or "could not store reference frame")
        version = self._pose_versions.get(source, (monitor.pose_uuid, {}))
        self._pose_versions[source] = (version[0], {**version[1], decision.regime: "local"})
