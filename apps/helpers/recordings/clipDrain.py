"""Pull a source's buffered video to disk while an event is still open.

The rewind buffer is RAM and holds one fixed window per camera — 45 s by default. A
rule's ``max_duration_s`` is a free number in the editor, so an event can legitimately
run far longer than that window. Cutting only at the closing edge then keeps whatever
survived: a ten-minute visit against a 45 s buffer yields 45 s, silently, with the front
of the event evicted long before anything asked for it.

This closes that gap without giving up the retroactive cut. While an event is open, the
material behind it is copied out to disk **before it ages out**, in chunks; at the
closing edge the chunks and the still-buffered tail are concatenated into the finished
clip. The buffer stays the same size, events become effectively unbounded, and nothing
has to be predicted at event start.

Three properties are deliberate:

* **Per source, not per event.** Two rules open at once on one camera share one drain
  and one set of chunks. Draining per event would copy the same video twice, which is
  precisely the advantage this design has over recording each event live.
* **Idle costs nothing.** No events open means no cursor, no chunks and no calls. The
  overwhelming majority of events close inside the buffer and never touch this path.
* **A gap is reported, never hidden.** If material is evicted before a drain reaches it
  the chunk list carries the discontinuity, and the finished recording says so rather
  than presenting a clip with a silent hole.
"""

import asyncio
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, List, Optional, Protocol, Sequence, Tuple

from apps.helpers.logUtils import TaskLogFn

from ..timeUtils import parse_iso_utc

logger = logging.getLogger(__name__)

#: How close to "now" a drain is willing to read. MediaMTX is still writing the current
#: segment, so asking for it returns a partial or nothing at all; staying one segment
#: behind is what makes every drained chunk whole.
SEGMENT_LAG_S = 6.0

#: Fraction of the retention window a drain is allowed to fall behind before it must
#: run. A third leaves two thirds of the window as margin for a stalled loop, a slow
#: inference call or a paused task — all of which delay the next drain.
DRAIN_FRACTION = 1.0 / 3.0

#: Never drain more often than this regardless of how short the retention is, so a
#: misconfigured 3 s buffer cannot turn into a busy loop against the playback server.
MIN_DRAIN_INTERVAL_S = 5.0

#: How far the extractor's actual window may differ from the requested one before it
#: counts as lost video rather than segment boundaries and rounding.
_CLAMP_TOLERANCE_S = 0.5

#: How far a segment map's own total may sit from the measured file before the map is
#: refused. Tight, because its purpose is placing boxes: a map that is a second out
#: draws every box after the discrepancy a second late.
_MAP_TOLERANCE_S = 0.75

#: A part's hidden head shorter than this is timestamp rounding, not frames to re-time.
_HEAD_TOLERANCE_S = 0.001


class ExtractFn(Protocol):
    """Cut ``[start, start+duration_s)`` from the buffer into ``dest``."""

    def __call__(self, start: datetime, duration_s: float, dest: Path) -> Awaitable[dict]: ...


@dataclass(frozen=True)
class DrainedChunk:
    """One stretch of video already rescued from the buffer."""

    path: Path
    start: datetime
    end: datetime
    #: True when material was evicted between the previous chunk and this one. Carried
    #: on the chunk rather than the drain so it survives into assembly, where the
    #: finished recording needs to declare it.
    gap_before: bool = False
    #: The wallclock sub-windows this chunk's file actually holds, in order. A chunk cut
    #: from a discontinuously recorded stream spans holes, so its own `[start, end)` is
    #: not a promise that every instant inside it is present. Empty means unreported,
    #: which callers must treat as "unknown", never as "contiguous".
    covered: tuple = ()

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()


class ClipDrain:
    """Per-source drain state. One instance per source with an open event."""

    def __init__(
        self,
        source_uuid: str,
        retention_s: float,
        extract: ExtractFn,
        chunk_root: Path,
        lead_s: float = 10.0,
        interval_s: Optional[float] = None,
        log: Optional[TaskLogFn] = None,
    ) -> None:
        self.source_uuid = source_uuid
        self.retention_s = float(retention_s)
        self._extract = extract
        self._chunk_root = Path(chunk_root)
        # How far back of the event's own start to begin. Pre-roll lives in front of the
        # event, so a drain that started at the event's start would let exactly the
        # pre-roll age out — the one part of the clip that cannot be re-derived.
        self.lead_s = float(lead_s)
        self.interval_s = float(interval_s) if interval_s else self._default_interval(retention_s)
        self._log = log or (lambda _msg, _level=logging.INFO: None)
        #: Everything up to here has been copied out. None means no event is open.
        self._cursor: Optional[datetime] = None
        self._chunks: List[DrainedChunk] = []
        self._pending_gap = False

    @staticmethod
    def _default_interval(retention_s: float) -> float:
        """Derived from the window rather than fixed, so it stays correct if retention changes."""
        return max(MIN_DRAIN_INTERVAL_S, float(retention_s) * DRAIN_FRACTION)

    # ------------------------------------------------------------------ state

    @property
    def active(self) -> bool:
        return self._cursor is not None

    @property
    def chunks(self) -> List[DrainedChunk]:
        return list(self._chunks)

    def note_open(self, event_start: datetime) -> None:
        """Arm the drain for an event that opened at `event_start` (wallclock).

        Idempotent, and it never moves the cursor forward: with two rules open on one
        camera the earliest start wins, because the later event's material is a subset
        of what the earlier one already needs.
        """
        if self._cursor is None:
            self._cursor = event_start - timedelta(seconds=self.lead_s)

    def note_idle(self) -> None:
        """No events open: drop the chunks and disarm.

        Called every pass rather than only on transitions, so a drain cannot survive an
        event that ended through a path that forgot to tell it.
        """
        if self._cursor is None and not self._chunks:
            return
        self.discard()

    def due(self, now: datetime) -> bool:
        if self._cursor is None:
            return False
        # Measured from the cursor, not from the last call: what matters is how much
        # un-rescued material is standing in the buffer, not how long ago we ran.
        behind = (now - self._cursor).total_seconds() - SEGMENT_LAG_S
        return behind >= self.interval_s

    # ------------------------------------------------------------------ work

    async def drain(self, now: datetime) -> Optional[DrainedChunk]:
        """Copy everything between the cursor and one segment ago out to disk."""
        if self._cursor is None:
            return None
        end = now - timedelta(seconds=SEGMENT_LAG_S)
        start = self._cursor
        duration = (end - start).total_seconds()
        if duration <= 0:
            return None

        # Material older than the window is already gone. Skip forward to what still
        # exists rather than asking for it and failing the whole drain — and remember
        # that the result has a hole in it.
        oldest = now - timedelta(seconds=self.retention_s)
        if start < oldest:
            lost = (oldest - start).total_seconds()
            self._pending_gap = True
            self._log(
                f"Clip drain on {self.source_uuid} fell behind by {lost:.0f}s; that much of "
                "the event was evicted from the buffer before it could be copied out"
            )
            start = oldest
            duration = (end - start).total_seconds()
            if duration <= 0:
                self._cursor = end
                return None

        dest = self._chunk_path(start)
        try:
            result = await self._extract(start=start, duration_s=duration, dest=dest) or {}
        except Exception as e:
            # A failed drain must not advance the cursor: the next pass retries the same
            # window, and only genuine eviction (handled above) is allowed to lose it.
            self._log(f"Clip drain on {self.source_uuid} failed: {e}", logging.WARNING)
            return None

        # What the extractor actually cut, which is NOT always what was asked for. It
        # clamps the window to what the buffer holds at both ends, and the far end is the
        # one that bites: a drain reads up to `now - SEGMENT_LAG_S`, and MediaMTX may not
        # have flushed that far yet.
        #
        # Recording the *requested* span here was a silent three-way bug. The chunk
        # overstated its own length, so `sum(c.duration_s)` gave the assembled clip a
        # `durationS` longer than the file (a real one declared 246.4 s against 231.2 s,
        # putting its last box 14 s past the end of the video); `gap_before` stayed False,
        # because the eviction check above only covers material lost *before* the window,
        # so `hasGap` never fired and the overlay was not suppressed; and the cursor
        # advanced past material that was never copied, making the hole permanent.
        #
        # A backend that reports neither field (a test double, or one with nothing to
        # add) falls back to the requested window — the previous behaviour exactly.
        actual_start = parse_iso_utc(result.get("startedAt")) or start
        # Presence, not truthiness. A backend that successfully cut nothing reports
        # `durationS: 0.0`, and treating that as "no report" reinstates all three faces
        # of the bug above — the chunk claims the whole requested span, `short_tail`
        # computes false, and the cursor jumps past video that was never copied.
        # The *charged* span, not the playing length. They differ when the cut spans a
        # hole: `durationS` is then measured off the file and is shorter than the
        # wallclock it covers, so deriving the end from it rewinds the cursor into video
        # this chunk already holds and the next drain copies it a second time. The hole
        # is described by `coveredRanges` instead.
        reported_duration = result.get("clampedDurationS", result.get("durationS"))
        actual_duration = duration if reported_duration is None else max(0.0, float(reported_duration))
        actual_end = actual_start + timedelta(seconds=actual_duration)

        # Tolerance, because a clamp of a few hundred milliseconds is segment boundaries
        # and rounding rather than lost video, and flagging it would mark every ordinary
        # clip as gapped.
        clamped_head = (actual_start - start).total_seconds() > _CLAMP_TOLERANCE_S
        short_tail = (end - actual_end).total_seconds() > _CLAMP_TOLERANCE_S
        if clamped_head:
            self._log(
                f"Clip drain on {self.source_uuid}: the buffer no longer held "
                f"{(actual_start - start).total_seconds():.0f}s of the requested window"
            )

        covered = tuple(
            (parse_iso_utc(w.get("startedAt")), float(w.get("durationS") or 0.0))
            for w in (result.get("coveredRanges") or [])
            if parse_iso_utc(w.get("startedAt")) is not None
        )
        chunk = DrainedChunk(
            path=dest,
            start=actual_start,
            end=actual_end,
            covered=covered,
            # A head clamp is eviction by another route — material that existed when the
            # window was chosen and was gone by the time it was read — so it is the same
            # discontinuity `_pending_gap` reports, and the finished clip must declare it.
            gap_before=self._pending_gap or clamped_head,
        )
        self._pending_gap = False
        self._chunks.append(chunk)
        # The actual end, not the requested one. A short tail is material that has not
        # been flushed *yet* rather than material that is gone, so leaving the cursor
        # there makes the next drain ask for it again instead of skipping it — which is
        # what turns a transient flush lag into a permanent hole. If it really never
        # arrives, the eviction branch above eventually forces the cursor forward and
        # declares the gap.
        self._cursor = actual_end if short_tail else end
        return chunk

    def chunks_for(self, start: datetime, end: datetime) -> List[DrainedChunk]:
        """Chunks overlapping `[start, end)`, in order."""
        return [c for c in self._chunks if c.end > start and c.start < end]

    def discard(self) -> None:
        """Delete every chunk and disarm. Safe to call repeatedly."""
        for chunk in self._chunks:
            try:
                chunk.path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove drained chunk %s", chunk.path, exc_info=True)
        self._chunks = []
        self._cursor = None
        self._pending_gap = False

    def _chunk_path(self, start: datetime) -> Path:
        stamp = start.strftime("%Y%m%d-%H%M%S-%f")
        return self._chunk_root / self.source_uuid / f"{stamp}.mp4"


def sweep_chunk_root(chunk_root: Path) -> int:
    """Delete chunks left behind by a previous process. Returns how many were removed.

    Chunks are worthless across a restart — the events they belonged to were force-closed
    and their clips already cut or lost — but they are full-rate video, so leaving them
    is a slow disk leak that nothing else would ever clean up.
    """
    root = Path(chunk_root)
    if not root.exists():
        return 0
    removed = 0
    for path in root.rglob("*.mp4"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            logger.debug("Could not sweep drained chunk %s", path, exc_info=True)
    for staging in list(root.rglob(".concat-*")):
        if staging.is_dir():
            shutil.rmtree(staging, ignore_errors=True)
    return removed


def _packet_span(path: Path) -> Optional[Tuple[float, float]]:
    """First video packet's PTS and the end of the last one, in the file's own timeline.

    Edit lists applied, so a head hidden by one reads as negative.
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,duration_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first: Optional[float] = None
    last_end: Optional[float] = None
    for line in out.splitlines():
        fields = line.split(",")
        try:
            pts = float(fields[0])
        except ValueError:
            continue
        try:
            duration = float(fields[1]) if len(fields) > 1 else 0.0
        except ValueError:
            duration = 0.0
        first = pts if first is None else min(first, pts)
        last_end = pts + duration if last_end is None else max(last_end, pts + duration)
    if first is None or last_end is None:
        return None
    return first, last_end


def _drop_edit_list(src: Path, dest: Path) -> bool:
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ignore_editlist", "1", "-i", str(src)]
    # `-map 0` keeps every stream in its original order; the concat demuxer pairs streams
    # by index, so a part whose streams were reordered lands in the wrong tracks.
    cmd += ["-map", "0", "-c", "copy", "-f", "mp4", str(dest)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0


def _seamless_entries(parts: Sequence[Tuple[Path, bool]], staging: Path) -> List[Tuple[Path, Optional[float]]]:
    """Concat-list entries `(file, outpoint)` for `(part, continues_previous)` pairs.

    A continuing part with an edit-list head (negative first PTS) is replaced by a remux
    of itself without the edit list, written into `staging`; its predecessor's outpoint
    is set to the instant that head starts. Outpoint is seconds in the predecessor's own
    timeline, or None for no cut.
    """
    entries: List[List[Any]] = []  # [file, outpoint, timeline end]
    for path, continues in parts:
        span = _packet_span(path)
        fed = path
        if continues and entries and span is not None and span[0] < -_HEAD_TOLERANCE_S:
            previous = entries[-1]
            cut = previous[2] - (-span[0]) if previous[2] is not None else None
            raw = staging / f"{len(entries):03d}.mp4"
            if cut is not None and cut > 0 and _drop_edit_list(path, raw):
                previous[1] = cut
                fed = raw
                span = _packet_span(raw)
        entries.append([fed, None, span[1] if span else None])
    return [(entry[0], entry[1]) for entry in entries]


def concat_parts(
    parts: Sequence[Path],
    dest: Path,
    max_length_s: Optional[float] = None,
    contiguous: Optional[Sequence[bool]] = None,
) -> int:
    """Join `parts` into `dest` with the concat demuxer, returning the byte count.

    Stream copy, never a re-encode: every part came out of the same camera's recording
    through the same playback server, so the codec parameters are identical by
    construction and joining is a container-level operation.

    `contiguous[i]` is True when part `i` begins exactly where part `i - 1` ends; only
    those seams are re-timed (see `_seamless_entries`). Omitted or short: False.

    `-fflags +genpts` is not optional here. Each part carries its own timeline starting
    near zero, so concatenating them without regenerating timestamps produces
    non-monotonic DTS — which players show as a clip that freezes or jumps at every
    boundary rather than as an error.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    flags = list(contiguous) if contiguous is not None else []
    flags += [False] * (len(parts) - len(flags))
    kept: List[Tuple[Path, bool]] = []
    follows = True
    for path, continues in zip(parts, flags):
        if not (path.exists() and path.stat().st_size > 0):
            follows = False
            continue
        kept.append((path, bool(continues) and follows))
        follows = True
    if not kept:
        raise ValueError("No parts to concatenate")

    staging = Path(tempfile.mkdtemp(prefix=".concat-", dir=kept[0][0].parent))
    list_path = staging / "list.txt"
    try:
        lines: List[str] = []
        for path, outpoint in _seamless_entries(kept, staging):
            # The concat demuxer's own quoting rule: single quotes are escaped as '\''.
            escaped = str(path).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            if outpoint is not None:
                lines.append(f"outpoint {outpoint:.6f}")
        list_path.write_text("\n".join(lines) + "\n")

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-fflags",
            "+genpts",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
        ]
        if max_length_s and max_length_s > 0:
            # Trims the tail, keeping the head — the same end the single-cut path keeps, so
            # a capped clip means the same thing however it was produced.
            cmd += ["-t", f"{max_length_s:.3f}"]
        # Named explicitly because the output goes to `<name>.mp4.part` — written under a
        # temporary name so the orphan sweep and the file endpoint never see a half-written
        # clip — and ffmpeg picks its muxer from the *extension*. `.part` matches none, so
        # without this every assembled clip died with "Unable to find a suitable output
        # format", surfacing as a bare `Invalid argument` on the output path that reads like
        # a disk or permissions fault.
        cmd += ["-f", "mp4"]
        cmd.append(str(partial))

        proc = subprocess.run(cmd, capture_output=True, timeout=300)
        if proc.returncode != 0 or not partial.exists():
            raise RuntimeError(f"ffmpeg concat failed: {proc.stderr[-300:].decode('utf-8', 'replace')}")
        size = partial.stat().st_size
        partial.replace(dest)
        return size
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


async def assemble(
    chunks: Sequence[DrainedChunk],
    tail: Optional[Path],
    dest: Path,
    max_length_s: Optional[float] = None,
    tail_start: Optional[datetime] = None,
    tail_actual_start: Optional[datetime] = None,
    tail_covered: Optional[Sequence] = None,
) -> dict:
    """Concatenate drained chunks plus the still-buffered tail into one clip.

    `tail_start` and `tail_actual_start` are the window the tail was asked for and the
    one it was cut from. They are the only place the chunk-to-tail seam can be checked:
    every other seam is between two chunks, and a tail clamped forward opens a hole in
    the finished clip that no chunk's `gap_before` describes.
    """
    from .playbackClient import probe_duration_s

    # The seam between the last chunk and the tail, which `gap_before` cannot carry —
    # it lives on chunks, and the tail is not one.
    tail_gap = False
    if tail is not None and tail_start is not None and tail_actual_start is not None:
        tail_gap = (tail_actual_start - tail_start).total_seconds() > _CLAMP_TOLERANCE_S
    parts = [c.path for c in chunks]
    contiguous = [index > 0 and not c.gap_before for index, c in enumerate(chunks)]
    if tail is not None:
        parts.append(tail)
        contiguous.append(bool(chunks) and not tail_gap)
    size = await asyncio.to_thread(concat_parts, parts, dest, max_length_s, contiguous)
    started_at = chunks[0].start if chunks else None
    measured = await probe_duration_s(dest)
    segments = segment_map(chunks, tail, tail_covered or (), measured)
    return {
        "path": str(dest),
        "sizeBytes": size,
        "startedAt": started_at.isoformat() if started_at else None,
        "partCount": len(parts),
        # Declared rather than smoothed over: a clip missing a stretch in the middle is
        # a different artifact from a complete one, and only this layer knows.
        #
        # `chunks[1:]`, deliberately. A gap before the *first* chunk is a discontinuity
        # ahead of any video in the clip: `startedAt` is `chunks[0].start`, the material
        # that actually got cut, so every box still lands where it belongs and the
        # sidecar is exactly right. Counting it cost the whole clip its overlay whenever
        # the buffer held less than the requested pre-roll — a routine occurrence after
        # a relay restart. Only an interior gap slides the boxes off the picture.
        "hasGap": any(c.gap_before for c in chunks[1:]) or tail_gap,
        # Reported separately because it is still true and still worth knowing — the
        # clip really did start later than asked — it just does not invalidate the
        # overlay the way an interior gap does.
        "headClamped": bool(chunks[0].gap_before) if chunks else False,
        # Measured, so a caller never has to trust the parts' arithmetic. The parts
        # report what they hold and the concat is a stream copy, so this agrees with
        # their sum; where it does not, this is the figure a player can seek within.
        "measuredDurationS": measured,
        # Where each surviving stretch of wallclock landed in the finished video, so
        # boxes can be placed across a clip whose timeline has holes. `None` when the
        # parts did not report their coverage or when it disagrees with the file — see
        # `segment_map`.
        "segments": segments,
    }


def segment_map(
    chunks: Sequence[DrainedChunk],
    tail: Optional[Path],
    tail_covered: Sequence,
    measured_s: Optional[float],
) -> Optional[List[dict]]:
    """Where each held stretch of wallclock sits in the concatenated video.

    Returns `None` unless the map can be checked against the file. A map is only usable
    if the coverage the parts reported adds up to the video that was actually written:
    `/list` is advisory, and placing boxes from a map that disagrees with the file would
    put them in the wrong place — the failure this whole path exists to prevent. Without
    a map a caller must fall back to suppressing the overlay, which is wrong-but-safe.
    """
    windows: List[tuple] = []
    for chunk in chunks:
        if not chunk.covered:
            return None
        windows.extend(chunk.covered)
    if tail is not None:
        if not tail_covered:
            return None
        windows.extend(tail_covered)
    if not windows:
        return None

    return map_from_windows(windows, measured_s)


def map_from_windows(windows: Sequence, measured_s: Optional[float]) -> Optional[List[dict]]:
    """Lay `(wall_start, duration)` windows end to end in video time, checked against the file.

    Returns `None` when the windows' own total disagrees with what was written, which is
    the only guard against placing boxes from a coverage report `/get` did not honour.
    """
    offset = 0.0
    out: List[dict] = []
    for start, duration in windows:
        if duration <= 0:
            continue
        out.append({"videoOffsetS": round(offset, 4), "wallStart": start.isoformat(), "durationS": round(duration, 4)})
        offset += duration
    if not out:
        return None
    if measured_s is None or abs(offset - measured_s) > _MAP_TOLERANCE_S:
        return None
    return out
