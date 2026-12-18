import cv2
import numpy as np
import pytest

from apps.helpers.presence import cameraPose as cp


def _scene(seed: int, colour: bool = True, w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 90, np.uint8)
    for _ in range(140):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        if not colour:
            c = (c[0],) * 3
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
    return img


def _shifted(img: np.ndarray, fraction: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, fraction * w], [0, 1, 0]]), (w, h), borderValue=(90, 90, 90))


def _relit(img: np.ndarray, gain: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


class TestCompare:
    def test_same_view_under_different_light_is_the_same_pose(self):
        room = _scene(1)
        assert cp.compare(cp.signature(room), cp.signature(_relit(room, 0.6))).outcome == "same"

    def test_a_small_pan_is_a_move(self):
        room = _scene(1)
        result = cp.compare(cp.signature(room), cp.signature(_shifted(room, 0.06)))
        assert result.outcome == "shifted"
        assert result.shift_fraction == pytest.approx(0.06, abs=0.01)

    def test_a_different_room_does_not_match(self):
        assert cp.compare(cp.signature(_scene(1)), cp.signature(_scene(2))).outcome == "mismatch"

    def test_ir_frames_are_their_own_regime(self):
        assert cp.classify_regime(_scene(1, colour=False)) == cp.REGIME_NIGHT
        assert cp.classify_regime(_scene(1)) == cp.REGIME_DAY


class TestMonitor:
    def _monitor_at(self, room, at=0.0):
        monitor = cp.PoseMonitor()
        first = monitor.evaluate(at, room)
        assert first.kind == "initial"
        monitor.pose_uuid = "pose-1"
        return monitor

    def test_a_displaced_view_twice_in_a_row_is_a_move_dated_from_the_first(self):
        room = _scene(1)
        monitor = self._monitor_at(room)
        assert monitor.evaluate(600, _shifted(room, 0.08)) is None
        decision = monitor.evaluate(900, _shifted(room, 0.08))
        assert decision.kind == "moved"
        assert decision.started_at == 600

    def test_a_clean_match_in_between_cancels_the_suspicion(self):
        room = _scene(1)
        monitor = self._monitor_at(room)
        assert monitor.evaluate(600, _shifted(room, 0.08)) is None
        assert monitor.evaluate(900, room) is None
        assert monitor.evaluate(1200, _shifted(room, 0.08)) is None

    def test_failing_to_match_all_night_is_not_a_move(self):
        room, unrecognisable = _scene(1), _scene(2)
        monitor = self._monitor_at(room)
        decisions = [monitor.evaluate(600 + i * 300, unrecognisable) for i in range(12 * 12)]  # 12 h
        assert all(d is None for d in decisions)

    def test_failing_to_match_for_a_whole_day_is_a_move(self):
        room, elsewhere = _scene(1), _scene(2)
        monitor = self._monitor_at(room)
        decision = None
        t = 600.0
        while decision is None and t < 30 * 3600:
            decision = monitor.evaluate(t, elsewhere)
            t += 300
        assert decision is not None and decision.kind == "moved"
        assert decision.started_at == 600
        assert t - 300 >= cp.MISMATCH_CONFIRM_S

    def test_first_night_frame_becomes_the_night_reference(self):
        room = _scene(1)
        monitor = self._monitor_at(room)
        decision = monitor.evaluate(600, _scene(1, colour=False))
        assert decision.kind == "adopt_ref"
        assert decision.regime == cp.REGIME_NIGHT
