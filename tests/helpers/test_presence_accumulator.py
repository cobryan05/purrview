import pytest

from apps.helpers.presence import codec
from apps.helpers.presence.accumulator import PATH_DWELL_S, PATH_SEGMENT_S, PresenceAccumulator, TrackSighting

MINA, KITTY, FOUNTAIN = "mina", "kitty", "fountain"
T0 = 1_765_000_800.0  # on an hour boundary


def _run(acc, track_id, labels, start=T0, x=0.5, y=0.5, dx=0.0):
    """Feed one frame per second, one label per frame."""
    for i, label in enumerate(labels):
        acc.observe_tracks(start + i, 1.0, [TrackSighting(track_id, label, x + dx * i, y)])
    return start + len(labels)


class TestAttribution:
    def test_a_visit_goes_to_the_label_it_carried_longest(self):
        acc = PresenceAccumulator({MINA, KITTY})
        end = _run(acc, 1, [MINA] * 8 + [KITTY] * 3)
        acc.observe_tracks(end, 0.0, [], ended=[1])

        buckets, paths = acc.drain(end)

        assert [(b.label_uuid, b.total_s) for b in buckets] == [(MINA, 11.0)]
        assert [p.label_uuid for p in paths] == [MINA]

    def test_labels_not_opted_in_are_not_recorded(self):
        acc = PresenceAccumulator({MINA})
        end = _run(acc, 7, [FOUNTAIN] * 20)
        acc.observe_tracks(end, 0.0, [], ended=[7])
        assert acc.drain(end) == ([], [])

    def test_snapshot_sightings_feed_the_heatmap_but_never_a_path(self):
        acc = PresenceAccumulator({MINA})
        acc.observe_snapshot(T0, 60.0, [(MINA, 0.1, 0.9), (FOUNTAIN, 0.5, 0.5)])
        buckets, paths = acc.drain(T0)
        assert paths == []
        [bucket] = buckets
        assert bucket.total_s == 60.0
        assert bucket.grid[codec.cell_index(0.1, 0.9)] == 60.0


class TestPaths:
    def test_a_sleeping_cat_costs_a_point_a_minute_not_one_a_second(self):
        acc = PresenceAccumulator({MINA})
        end = _run(acc, 1, [MINA] * 600)  # ten minutes, not moving
        acc.observe_tracks(end, 0.0, [], ended=[1])
        [path] = acc.drain(end)[1]
        assert len(path.points) == pytest.approx(600 / PATH_DWELL_S + 1, abs=1)

    def test_a_walking_cat_keeps_its_route(self):
        acc = PresenceAccumulator({MINA})
        end = _run(acc, 1, [MINA] * 30, x=0.1, dx=0.025)
        acc.observe_tracks(end, 0.0, [], ended=[1])
        [path] = acc.drain(end)[1]
        assert len(path.points) == 30
        assert path.points[-1][1] == pytest.approx(0.1 + 0.025 * 29)

    def test_the_last_sighting_closes_the_path_even_without_moving_far(self):
        acc = PresenceAccumulator({MINA})
        end = _run(acc, 1, [MINA] * 20, x=0.5, dx=0.0005)
        acc.observe_tracks(end, 0.0, [], ended=[1])
        [path] = acc.drain(end)[1]
        assert path.points[-1][0] == 19.0
        assert path.ended_at == T0 + 19

    def test_long_tracks_are_cut_into_contiguous_segments(self):
        acc = PresenceAccumulator({MINA})
        end = _run(acc, 1, [MINA] * int(PATH_SEGMENT_S * 1.5))
        segments_so_far = acc.drain(end)[1]
        acc.observe_tracks(end, 0.0, [], ended=[1])
        rest = acc.drain(end)[1]
        assert len(segments_so_far) == 1
        assert len(rest) == 1
        assert rest[0].started_at == segments_so_far[0].ended_at


class TestPoseSwitch:
    def test_pending_data_from_the_moves_hour_follows_the_new_position(self):
        acc = PresenceAccumulator({MINA}, pose_uuid="old")
        acc.observe_snapshot(T0 - 1800, 10.0, [(MINA, 0.5, 0.5)])  # previous hour
        acc.observe_snapshot(T0 + 60, 20.0, [(MINA, 0.5, 0.5)])  # same hour as the move
        _run(acc, 1, [MINA] * 5, start=T0 + 120)

        acc.set_pose("new", since=T0 + 600)
        acc.observe_tracks(T0 + 700, 0.0, [], ended=[1])
        buckets, paths = acc.drain(T0 + 700)

        totals = {(b.pose_uuid, b.bucket_start): b.total_s for b in buckets}
        assert totals == {("old", T0 - 3600): 10.0, ("new", T0): 25.0}
        assert [p.pose_uuid for p in paths] == ["new"]
