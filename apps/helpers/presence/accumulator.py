"""Per-camera accumulation of where subjects spent their time, and the routes they took.

Pure: no DB, no clock. The watcher feeds it one call per analysed frame and drains it
periodically; `apps/tasks_server/tasks/_presence_recorder.py` owns the I/O.

**Attribution is per track, by the label it carried longest**, not per frame. The
tracker's label vote can flip a track mid-visit (Mina read as Kitty for a few seconds),
and per-frame attribution would split one visit between two cats. A track's cells are
held until a drain and credited to whichever opted-in label it spent the most seconds
as during that window.
"""

from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from apps.helpers.presence import codec

#: Minimum move, as a fraction of frame width, before a new path point is kept.
PATH_MOVE_FRACTION = 0.02
#: A stationary subject still gets a point this often, so dwell shows on the path.
PATH_DWELL_S = 60.0
#: Long tracks are cut into path segments of at most this length.
PATH_SEGMENT_S = 1800.0
#: A path needs at least this many points to be worth storing.
PATH_MIN_POINTS = 2
#: A track that dies is held this long for a successor to continue its path. A fast move
#: (a jump off a bed) outruns the tracker's IoU match, so it re-acquires the subject as a
#: new track id a frame or two later.
HANDOFF_S = 3.0
#: Furthest, as a fraction of the frame, a successor may start from the dead track's last sighting.
HANDOFF_MAX_DIST = 0.35
#: Pre-confirmation sightings held per track, replayed into its path once it confirms.
TENTATIVE_MAX = 30


@dataclass
class TrackSighting:
    track_id: Hashable
    label_uuid: str
    #: Normalised 0–1 position of the box's bottom-centre — where the subject stands.
    x: float
    y: float
    #: False when the tracker carried the track on its TTL without a detection; the box is stale.
    matched: bool = True


@dataclass
class HeatmapBucket:
    label_uuid: str
    pose_uuid: str
    bucket_start: float
    grid: np.ndarray
    total_s: float


@dataclass
class PathSegment:
    label_uuid: str
    pose_uuid: str
    started_at: float
    ended_at: float
    #: `(seconds since started_at, x, y)`
    points: List[Tuple[float, float, float]]


@dataclass
class _TrackState:
    pose_uuid: str
    #: (bucket_start, row, col) -> seconds, since the last drain.
    cells: Dict[Tuple[float, int, int], float] = field(default_factory=dict)
    cell_labels: Dict[str, float] = field(default_factory=dict)
    path_start: Optional[float] = None
    path: List[Tuple[float, float, float]] = field(default_factory=list)
    path_labels: Dict[str, float] = field(default_factory=dict)
    last_point_at: float = 0.0
    last_seen_at: float = 0.0
    last_seen_xy: Tuple[float, float] = (0.0, 0.0)
    #: Position of the last *kept* point, which the move threshold is measured from.
    last_xy: Tuple[float, float] = (0.0, 0.0)
    #: Set once a dead track's path has been joined onto this one; a track continues at most one.
    continued: bool = False


def _dominant(seconds_by_label: Dict[str, float], allowed: Set[str]) -> Optional[str]:
    candidates = [(s, label) for label, s in seconds_by_label.items() if label in allowed]
    if not candidates:
        return None
    return max(candidates)[1]


class PresenceAccumulator:
    """What one camera saw of the opted-in labels since the last drain."""

    def __init__(self, labels: Iterable[str] = (), pose_uuid: str = "") -> None:
        self.labels: Set[str] = set(labels)
        self.pose_uuid = pose_uuid
        self._tracks: Dict[Hashable, _TrackState] = {}
        self._buckets: Dict[Tuple[str, str, float], HeatmapBucket] = {}
        self._paths: List[PathSegment] = []
        #: Dead tracks whose path is held for a successor, until `last_seen_at + HANDOFF_S`.
        self._parked: List[_TrackState] = []
        #: track_id -> [(at, weight_s, sighting)] for tracks the tracker has not confirmed yet.
        self._tentative: Dict[Hashable, List[Tuple[float, float, TrackSighting]]] = {}

    def set_labels(self, labels: Iterable[str]) -> None:
        self.labels = set(labels)

    def set_pose(self, pose_uuid: str, since: float) -> None:
        """Switch to a new camera position that took effect at `since`.

        A move is confirmed some minutes after it happened, so live tracks and anything
        held from `since`'s hour onwards are re-tagged rather than closed out under the
        old position — the same boundary the server applies to rows already written.
        """
        if pose_uuid == self.pose_uuid:
            return
        old = self.pose_uuid
        boundary = codec.bucket_floor(since, codec.HOURLY_BUCKET_S)
        for state in [*self._tracks.values(), *self._parked]:
            state.pose_uuid = pose_uuid
        for key in [k for k in self._buckets if k[1] == old and k[2] >= boundary]:
            bucket = self._buckets.pop(key)
            bucket.pose_uuid = pose_uuid
            merged = self._buckets.get((key[0], pose_uuid, key[2]))
            if merged is None:
                self._buckets[(key[0], pose_uuid, key[2])] = bucket
            else:
                merged.grid += bucket.grid
                merged.total_s += bucket.total_s
        for path in self._paths:
            if path.pose_uuid == old and path.started_at >= since:
                path.pose_uuid = pose_uuid
        self.pose_uuid = pose_uuid

    def observe_tracks(
        self,
        at: float,
        weight_s: float,
        sightings: Sequence[TrackSighting],
        ended: Iterable[Hashable] = (),
        tentative: Sequence[TrackSighting] = (),
    ) -> None:
        """One frame of confirmed tracks. `weight_s` is how much time this frame stands for.

        `tentative` are this frame's unconfirmed tracks; a track's sightings from before it
        confirmed are replayed into its path when it does, so its route starts where it first appeared.
        """
        for s in sightings:
            state = self._tracks.get(s.track_id)
            if state is None:
                held = self._tentative.pop(s.track_id, [])
                if s.label_uuid not in self.labels:
                    continue
                state = self._tracks[s.track_id] = _TrackState(pose_uuid=self.pose_uuid)
                for h_at, h_weight, h in held:
                    self._observe(state, h_at, h_weight, h)
                self._observe(state, at, weight_s, s)
                self._adopt_parked(state)
            else:
                self._observe(state, at, weight_s, s)
            if state.path_start is not None and at - state.path_start >= PATH_SEGMENT_S:
                self._cut_path(state, keep_tail=True)
        held_now: Dict[Hashable, List[Tuple[float, float, TrackSighting]]] = {}
        for s in tentative:
            held = self._tentative.get(s.track_id, [])
            if s.matched:
                held = (held + [(at, weight_s, s)])[-TENTATIVE_MAX:]
            held_now[s.track_id] = held
        self._tentative = held_now
        for track_id in ended:
            if track_id in self._tracks:
                self._finish_track(track_id, at)
        self._release_parked(at)

    def _observe(self, state: _TrackState, at: float, weight_s: float, s: TrackSighting) -> None:
        self._add_cell(state.cells, at, s.x, s.y, weight_s)
        state.cell_labels[s.label_uuid] = state.cell_labels.get(s.label_uuid, 0.0) + weight_s
        state.path_labels[s.label_uuid] = state.path_labels.get(s.label_uuid, 0.0) + weight_s
        if s.matched:
            self._extend_path(state, at, s.x, s.y)

    def observe_snapshot(self, at: float, weight_s: float, sightings: Sequence[Tuple[str, float, float]]) -> None:
        """Detections from a snapshot-cadence source: no identity across frames, so heatmap only."""
        for label_uuid, x, y in sightings:
            if label_uuid not in self.labels:
                continue
            cells: Dict[Tuple[float, int, int], float] = {}
            self._add_cell(cells, at, x, y, weight_s)
            self._credit(label_uuid, self.pose_uuid, cells)

    def drain(self, at: float, final: bool = False) -> Tuple[List[HeatmapBucket], List[PathSegment]]:
        """Everything ready to write. `final` also closes open tracks' paths (shutdown)."""
        for track_id in list(self._tracks):
            if final:
                self._finish_track(track_id, at)
            else:
                self._flush_cells(self._tracks[track_id])
        self._release_parked(at, everything=final)
        buckets = list(self._buckets.values())
        paths = self._paths
        self._buckets = {}
        self._paths = []
        return buckets, paths

    @property
    def open_tracks(self) -> int:
        return len(self._tracks)

    # internals

    @staticmethod
    def _add_cell(cells: Dict[Tuple[float, int, int], float], at: float, x: float, y: float, w: float) -> None:
        if w <= 0:
            return
        row, col = codec.cell_index(x, y)
        key = (codec.bucket_floor(at, codec.HOURLY_BUCKET_S), row, col)
        cells[key] = cells.get(key, 0.0) + w

    def _credit(self, label_uuid: str, pose_uuid: str, cells: Dict[Tuple[float, int, int], float]) -> None:
        for (bucket_start, row, col), seconds in cells.items():
            key = (label_uuid, pose_uuid, bucket_start)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = self._buckets[key] = HeatmapBucket(
                    label_uuid, pose_uuid, bucket_start, codec.empty_grid(), 0.0
                )
            bucket.grid[row, col] += seconds
            bucket.total_s += seconds

    def _flush_cells(self, state: _TrackState) -> None:
        label = _dominant(state.cell_labels, self.labels)
        if label is not None and state.cells:
            self._credit(label, state.pose_uuid, state.cells)
        state.cells = {}
        state.cell_labels = {}

    def _extend_path(self, state: _TrackState, at: float, x: float, y: float) -> None:
        state.last_seen_at = at
        state.last_seen_xy = (x, y)
        if state.path_start is None:
            state.path_start = at
            state.path = [(0.0, x, y)]
            state.last_point_at = at
            state.last_xy = (x, y)
            return
        dx, dy = x - state.last_xy[0], y - state.last_xy[1]
        if (dx * dx + dy * dy) ** 0.5 >= PATH_MOVE_FRACTION or at - state.last_point_at >= PATH_DWELL_S:
            state.path.append((at - state.path_start, x, y))
            state.last_point_at = at
            state.last_xy = (x, y)

    @staticmethod
    def _closed_points(state: _TrackState) -> List[Tuple[float, float, float]]:
        """The path with its last sighting appended, even if it moved too little to be kept."""
        points = list(state.path)
        if points and state.path_start is not None and state.last_seen_at - state.path_start > points[-1][0]:
            points.append((state.last_seen_at - state.path_start, *state.last_seen_xy))
        return points

    def _cut_path(self, state: _TrackState, keep_tail: bool) -> None:
        start = state.path_start
        if start is not None:
            points = self._closed_points(state)
            label = _dominant(state.path_labels, self.labels)
            if label is not None and len(points) >= PATH_MIN_POINTS:
                self._paths.append(PathSegment(label, state.pose_uuid, start, state.last_seen_at, points))
        state.path_labels = {}
        if keep_tail and start is not None:
            state.path_start = state.last_seen_at
            state.path = [(0.0, *state.last_seen_xy)]
            state.last_point_at = state.last_seen_at
            state.last_xy = state.last_seen_xy
        else:
            state.path_start = None
            state.path = []

    def _finish_track(self, track_id: Hashable, at: float) -> None:
        state = self._tracks.pop(track_id)
        self._flush_cells(state)
        if state.path_start is None:
            return
        successor = next((s for s in self._tracks.values() if self._continues(state, s)), None)
        if successor is not None:
            self._join(state, successor)
        else:
            self._parked.append(state)

    def _continues(self, dead: _TrackState, succ: _TrackState) -> bool:
        """Whether `succ` plausibly picked up the subject `dead` lost.

        It must have been born strictly after `dead`'s last real sighting: one born while
        `dead` was still being detected is a second subject, not a re-acquisition.
        """
        if succ.continued or succ.path_start is None or not succ.path or dead.pose_uuid != succ.pose_uuid:
            return False
        gap = succ.path_start - dead.last_seen_at
        if not 0.0 < gap <= HANDOFF_S:
            return False
        dx, dy = succ.path[0][1] - dead.last_seen_xy[0], succ.path[0][2] - dead.last_seen_xy[1]
        if (dx * dx + dy * dy) ** 0.5 > HANDOFF_MAX_DIST:
            return False
        label = _dominant(dead.path_labels, self.labels)
        return label is not None and label == _dominant(succ.path_labels, self.labels)

    def _join(self, dead: _TrackState, succ: _TrackState) -> None:
        """Prepend `dead`'s path to `succ`'s, so the route runs through the handoff."""
        assert dead.path_start is not None and succ.path_start is not None
        offset = succ.path_start - dead.path_start
        succ.path = self._closed_points(dead) + [(t + offset, x, y) for t, x, y in succ.path]
        succ.path_start = dead.path_start
        for label, seconds in dead.path_labels.items():
            succ.path_labels[label] = succ.path_labels.get(label, 0.0) + seconds
        succ.continued = True

    def _adopt_parked(self, state: _TrackState) -> None:
        for dead in self._parked:
            if self._continues(dead, state):
                self._parked.remove(dead)
                self._join(dead, state)
                return

    def _release_parked(self, at: float, everything: bool = False) -> None:
        keep = []
        for dead in self._parked:
            if everything or at - dead.last_seen_at > HANDOFF_S:
                self._cut_path(dead, keep_tail=False)
            else:
                keep.append(dead)
        self._parked = keep
