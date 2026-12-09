"""Detect that a camera has been physically moved, by matching frames against references.

Feature matching (ORB + RANSAC similarity transform) rather than pixel differencing,
because the things that change a picture without moving the camera — lights, a cat
asleep on the chair, the sun — move pixels but leave most of the room's corners where
they were. A move shifts *all* of them consistently, which is what the transform measures.

Frames are compared only against a reference of the same lighting regime: an IR night
picture and a colour day picture share too few features to match, and comparing across
them would read every dusk as a move.

`PoseMonitor` is pure: it owns no I/O and is handed wallclock times.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import cv2
import numpy as np

REGIME_DAY = "day"
REGIME_NIGHT = "night"

#: Mean absolute chroma (|R−G| + |B−G|)/2 below which a frame is treated as IR. HSV
#: saturation is useless here: near-black pixels read as highly saturated. Measured on
#: this install: RTSP IR frames 0.0, Ring IR 2–6, colour frames 4–19.
NIGHT_CHROMA = 3.0
#: Frames are compared at this width, whatever the analysis width.
COMPARE_WIDTH = 640
ORB_FEATURES = 1500
#: A frame with fewer keypoints than this (dark, fogged, lens covered) proves nothing.
MIN_KEYPOINTS = 60
#: Below this many RANSAC inliers the frames are not the same view. Measured: frames
#: from two different cameras never exceeded 9; one camera in good light gives hundreds.
MIN_INLIERS = 14
LOWE_RATIO = 0.8
#: A consistent shift beyond any of these is a move.
SHIFT_FRACTION = 0.03
SCALE_DELTA = 0.05
ROTATION_DEG = 2.0

#: How often each camera is checked while nothing looks wrong, and while it does.
CHECK_INTERVAL_S = 600.0
SUSPECT_INTERVAL_S = 300.0
#: A displaced match is strong evidence: this many in a row, with no clean match
#: between, declares a move.
SHIFTED_STRIKES = 2
#: A failed match is weak evidence — a dark room or a lamp switched off fails too. A move
#: on mismatches alone needs this long without a single clean match, which a full
#: day/night cycle of an unmoved camera essentially never produces.
MISMATCH_CONFIRM_S = 18 * 3600.0
#: A reference older than this is replaced by a matching frame, so slow drift (seasons,
#: rearranged furniture) does not accumulate into a false move.
REF_REFRESH_S = 7 * 86400.0


def classify_regime(bgr: np.ndarray) -> str:
    if bgr.ndim != 3:
        return REGIME_NIGHT
    small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    chroma = float((np.abs(r - g) + np.abs(b - g)).mean() / 2.0)
    return REGIME_NIGHT if chroma < NIGHT_CHROMA else REGIME_DAY


@dataclass
class Signature:
    keypoints: np.ndarray  # (n, 2) float32
    descriptors: Optional[np.ndarray]
    width: int
    height: int


def _gray_at_compare_width(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    if w != COMPARE_WIDTH:
        gray = cv2.resize(gray, (COMPARE_WIDTH, max(1, round(h * COMPARE_WIDTH / w))), interpolation=cv2.INTER_AREA)
    # Equalised so a dim room still yields corners; ORB's FAST threshold is absolute.
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


#: Fraction of the frame height, from the top, ignored when finding features. Cameras
#: burn a name/timestamp banner there, and text that stays put when the camera moves
#: votes for "not moved".
OSD_BAND = 0.08


def signature(bgr: np.ndarray) -> Signature:
    gray = _gray_at_compare_width(bgr)
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    mask[: int(gray.shape[0] * OSD_BAND), :] = 0
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    kps, desc = orb.detectAndCompute(gray, mask)
    pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    return Signature(pts, desc, gray.shape[1], gray.shape[0])


@dataclass
class Comparison:
    outcome: str  # "same" | "shifted" | "mismatch" | "inconclusive"
    inliers: int = 0
    shift_fraction: float = 0.0
    scale: float = 1.0
    rotation_deg: float = 0.0

    def as_detection(self) -> Dict[str, Any]:
        return {
            "outcome": self.outcome,
            "inliers": self.inliers,
            "shiftPct": round(self.shift_fraction * 100, 1),
            "scale": round(self.scale, 3),
            "rotationDeg": round(self.rotation_deg, 1),
        }


def compare(reference: Signature, current: Signature) -> Comparison:
    if len(current.keypoints) < MIN_KEYPOINTS or current.descriptors is None:
        return Comparison("inconclusive")
    if len(reference.keypoints) < MIN_KEYPOINTS or reference.descriptors is None:
        return Comparison("inconclusive")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(reference.descriptors, current.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return Comparison("mismatch", inliers=len(good))
    src = reference.keypoints[[m.queryIdx for m in good]]
    dst = current.keypoints[[m.trainIdx for m in good]]
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if matrix is None or inliers < MIN_INLIERS:
        return Comparison("mismatch", inliers=inliers)
    a, b = float(matrix[0, 0]), float(matrix[1, 0])
    scale = math.hypot(a, b)
    rotation = math.degrees(math.atan2(b, a))
    cx, cy = reference.width / 2.0, reference.height / 2.0
    mx = matrix[0, 0] * cx + matrix[0, 1] * cy + matrix[0, 2]
    my = matrix[1, 0] * cx + matrix[1, 1] * cy + matrix[1, 2]
    shift = math.hypot(mx - cx, my - cy) / reference.width
    moved = shift > SHIFT_FRACTION or abs(scale - 1.0) > SCALE_DELTA or abs(rotation) > ROTATION_DEG
    return Comparison("shifted" if moved else "same", inliers, shift, scale, rotation)


@dataclass
class PoseDecision:
    #: "initial" — no pose yet, open one with this frame.
    #: "adopt_ref" — first frame of this regime for the current pose; store it.
    #: "refresh_ref" — matches, but the stored reference is old; replace it.
    #: "moved" — open a new pose starting at `started_at`.
    kind: str
    regime: str
    started_at: float
    comparison: Optional[Comparison] = None


@dataclass
class _Ref:
    signature: Signature
    captured_at: float


@dataclass
class PoseMonitor:
    """One camera's pose state between checks."""

    pose_uuid: Optional[str] = None
    refs: Dict[str, _Ref] = field(default_factory=dict)
    next_check_at: float = 0.0
    shifted_strikes: int = 0
    suspect_since: Optional[float] = None
    last_comparison: Optional[Comparison] = None

    def due(self, now: float) -> bool:
        return now >= self.next_check_at

    def adopt_pose(self, pose_uuid: Optional[str], refs: Dict[str, "tuple[Signature, float]"]) -> None:
        self.pose_uuid = pose_uuid
        self.refs = {regime: _Ref(sig, at) for regime, (sig, at) in refs.items()}
        self._clear_suspicion()

    def set_ref(self, regime: str, sig: Signature, at: float) -> None:
        self.refs[regime] = _Ref(sig, at)

    def evaluate(self, now: float, frame: np.ndarray) -> Optional[PoseDecision]:
        regime = classify_regime(frame)
        current = signature(frame)
        decision = self._decide(now, regime, current)
        suspect = self.suspect_since is not None
        self.next_check_at = now + (SUSPECT_INTERVAL_S if suspect else CHECK_INTERVAL_S)
        if decision is not None and decision.kind in ("initial", "adopt_ref", "refresh_ref", "moved"):
            # The caller persists the frame; the monitor adopts it now so a failed write is
            # retried at the next refresh rather than re-deciding from stale refs.
            self.refs[regime] = _Ref(current, now)
            if decision.kind == "moved":
                self.refs = {regime: _Ref(current, now)}
        return decision

    def _decide(self, now: float, regime: str, current: Signature) -> Optional[PoseDecision]:
        if self.pose_uuid is None:
            if len(current.keypoints) < MIN_KEYPOINTS:
                return None
            return PoseDecision("initial", regime, now)
        ref = self.refs.get(regime)
        if ref is None:
            if len(current.keypoints) < MIN_KEYPOINTS:
                return None
            # Nothing of this regime to compare against. The other regime's reference is
            # the only evidence; if it clearly shows a displaced view, that is a strike,
            # otherwise the frame becomes this regime's reference.
            other = next(iter(self.refs.values()), None)
            if other is not None:
                result = compare(other.signature, current)
                self.last_comparison = result
                if result.outcome == "shifted":
                    return self._strike(now, regime, result)
            return PoseDecision("adopt_ref", regime, now)
        result = compare(ref.signature, current)
        self.last_comparison = result
        if result.outcome == "inconclusive":
            return None
        if result.outcome == "same":
            self._clear_suspicion()
            if now - ref.captured_at >= REF_REFRESH_S:
                return PoseDecision("refresh_ref", regime, now, result)
            return None
        return self._strike(now, regime, result)

    def _strike(self, now: float, regime: str, result: Comparison) -> Optional[PoseDecision]:
        if self.suspect_since is None:
            self.suspect_since = now
        if result.outcome == "shifted":
            self.shifted_strikes += 1
        confirmed = self.shifted_strikes >= SHIFTED_STRIKES or now - self.suspect_since >= MISMATCH_CONFIRM_S
        if not confirmed:
            return None
        started_at = self.suspect_since
        self._clear_suspicion()
        return PoseDecision("moved", regime, started_at, result)

    def _clear_suspicion(self) -> None:
        self.shifted_strikes = 0
        self.suspect_since = None
