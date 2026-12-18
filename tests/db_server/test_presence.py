import base64
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from apps.helpers.db.types import HeatmapBucketWrite, PresencePathWrite, Recording
from apps.helpers.presence import codec

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def _grid(cells, seconds=1.0):
    g = codec.empty_grid()
    for row, col in cells:
        g[row, col] += seconds
    return g


def _bucket(source, label, at, cells=((5, 5),), seconds=1.0, pose="", bucket_s=codec.HOURLY_BUCKET_S):
    grid = _grid(cells, seconds)
    return HeatmapBucketWrite(
        source_uuid=source,
        label_uuid=label,
        pose_uuid=pose,
        bucket_start=at,
        bucket_s=bucket_s,
        total_s=float(grid.sum()),
        grid_b64=codec.b64(codec.encode_grid(grid)),
    )


def _path(source, label, start, end, pose=""):
    return PresencePathWrite(
        source_uuid=source,
        label_uuid=label,
        pose_uuid=pose,
        started_at=start,
        ended_at=end,
        points_b64=codec.b64(codec.encode_points([(0, 0.1, 0.2), ((end - start).total_seconds(), 0.8, 0.9)])),
    )


def _decode_segment(segment) -> np.ndarray:
    raw = base64.b64decode(segment.grid_b64)
    return np.frombuffer(raw, dtype="<f4").reshape(segment.grid_h, segment.grid_w)


@pytest.fixture
async def cam(db_client):
    return (await db_client.add_source("cam", "FfmpegImageProvider", {"video_path": "rtsp://x"})).uuid


@pytest.fixture
async def cat_tree(db_client):
    cat = await db_client.add_label("Cat")
    mina = await db_client.add_label("Mina", parent_uuid=cat.uuid)
    return cat.uuid, mina.uuid


class TestRecordPresence:
    async def test_repeated_flushes_into_one_bucket_add_up(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        await db_client.record_presence([_bucket(cam, mina, T0, seconds=2.0)], [])
        await db_client.record_presence([_bucket(cam, mina, T0, seconds=3.0)], [])

        [segment] = await db_client.presence_heatmap(cam, [mina], T0, T0 + timedelta(hours=1))
        assert segment.total_s == pytest.approx(5.0)
        assert _decode_segment(segment)[5, 5] == pytest.approx(5.0)

    async def test_rows_for_a_deleted_camera_do_not_sink_the_batch(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        written = await db_client.record_presence(
            [_bucket("no-such-camera", mina, T0), _bucket(cam, mina, T0)],
            [_path("no-such-camera", mina, T0, T0 + timedelta(seconds=30))],
        )
        assert written == (1, 0)


class TestHeatmapQuery:
    async def test_parent_label_includes_children_only_when_asked(self, http_client, db_client, cam, cat_tree):
        cat, mina = cat_tree
        await db_client.record_presence([_bucket(cam, mina, T0, seconds=4.0)], [])
        params = {
            "source_uuid": cam,
            "label_uuid": cat,
            "start": T0.isoformat(),
            "end": (T0 + timedelta(hours=2)).isoformat(),
        }

        with_children = (await http_client.get("/api/presence/heatmap", params=params)).json()
        without = (
            await http_client.get("/api/presence/heatmap", params={**params, "include_descendants": "false"})
        ).json()

        assert with_children["status"] == "success"
        assert [s["totalS"] for s in with_children["segments"]] == [4.0]
        assert without["segments"] == []

    async def test_buckets_outside_the_range_are_left_out(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        await db_client.record_presence(
            [_bucket(cam, mina, T0, seconds=1.0), _bucket(cam, mina, T0 + timedelta(hours=5), seconds=7.0)], []
        )
        [segment] = await db_client.presence_heatmap(cam, [mina], T0, T0 + timedelta(hours=1))
        assert segment.total_s == pytest.approx(1.0)


class TestCameraPoses:
    async def test_a_move_splits_the_map_at_the_hour_it_was_detected(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        first = await db_client.open_camera_pose(cam, T0, {"reason": "initial"})
        await db_client.record_presence(
            [
                _bucket(cam, mina, T0, cells=[(1, 1)], seconds=2.0, pose=first.uuid),
                _bucket(cam, mina, T0 + timedelta(hours=3), cells=[(9, 9)], seconds=5.0, pose=first.uuid),
            ],
            [],
        )
        # Confirmed partway through the fourth hour; the watcher was still tagging the old pose.
        moved = await db_client.open_camera_pose(cam, T0 + timedelta(hours=3, minutes=40), {"reason": "moved"})

        segments = await db_client.presence_heatmap(cam, [mina], T0, T0 + timedelta(hours=6))
        by_pose = {s.pose_uuid: s for s in segments}
        assert set(by_pose) == {first.uuid, moved.uuid}
        assert by_pose[first.uuid].total_s == pytest.approx(2.0)
        assert by_pose[moved.uuid].total_s == pytest.approx(5.0)
        poses = await db_client.list_camera_poses(cam)
        assert poses[0].ended_at == moved.started_at

    async def test_untagged_history_stays_apart_from_the_first_position(self, db_client, cam, cat_tree):
        # Backfilled rows carry no position; filing them under the first one detected
        # would put a moved camera's old view under its new one.
        _, mina = cat_tree
        await db_client.record_presence([_bucket(cam, mina, T0, seconds=3.0)], [])
        pose = await db_client.open_camera_pose(cam, T0 + timedelta(hours=1), {"reason": "initial"})
        await db_client.record_presence([_bucket(cam, mina, T0 + timedelta(hours=1), seconds=2.0, pose=pose.uuid)], [])

        segments = await db_client.presence_heatmap(cam, [mina], T0, T0 + timedelta(hours=2))
        assert {s.pose_uuid: s.total_s for s in segments} == {"": 3.0, pose.uuid: 2.0}

    async def test_dismissing_a_move_merges_data_refs_and_late_writes(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        first = await db_client.open_camera_pose(cam, T0, {}, ref=("day", b"old-day", 640, 360))
        await db_client.record_presence([_bucket(cam, mina, T0, seconds=1.0, pose=first.uuid)], [])
        false_move = await db_client.open_camera_pose(
            cam, T0 + timedelta(hours=2), {"reason": "moved"}, ref=("day", b"new-day", 640, 360)
        )
        await db_client.record_presence(
            [_bucket(cam, mina, T0 + timedelta(hours=2), seconds=2.0, pose=false_move.uuid)], []
        )

        survivor = await db_client.dismiss_camera_pose(false_move.uuid)
        # A watcher that has not yet noticed the dismissal keeps tagging the merged pose.
        await db_client.record_presence(
            [_bucket(cam, mina, T0 + timedelta(hours=3), seconds=4.0, pose=false_move.uuid)], []
        )

        assert survivor.uuid == first.uuid
        assert survivor.ended_at is None
        [segment] = await db_client.presence_heatmap(cam, [mina], T0, T0 + timedelta(hours=6))
        assert segment.pose_uuid == first.uuid
        assert segment.total_s == pytest.approx(7.0)
        assert (await db_client.get_camera_pose_ref(first.uuid, "day")).jpeg == b"new-day"
        assert [p.uuid for p in await db_client.list_camera_poses(cam)] == [first.uuid]

    async def test_the_first_position_cannot_be_dismissed(self, http_client, db_client, cam):
        first = await db_client.open_camera_pose(cam, T0, {})
        body = (await http_client.post(f"/api/presence/poses/{first.uuid}/dismiss")).json()
        assert body["status"] == "failure"
        assert [p.uuid for p in await db_client.list_camera_poses(cam)] == [first.uuid]


class TestRollup:
    async def test_rollup_keeps_totals_and_never_double_counts(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        day = datetime(2026, 11, 1, tzinfo=timezone.utc)
        await db_client.record_presence(
            [_bucket(cam, mina, day + timedelta(hours=h), seconds=1.0) for h in (1, 5, 23)]
            + [_bucket(cam, mina, day + timedelta(days=1, hours=2), seconds=10.0)],
            [],
        )
        whole = (day, day + timedelta(days=2))
        before = sum(s.total_s for s in await db_client.presence_heatmap(cam, [mina], *whole))

        folded = await db_client.rollup_presence_heatmaps(day + timedelta(days=1))
        # Running it again must not fold the daily rows it just wrote.
        again = await db_client.rollup_presence_heatmaps(day + timedelta(days=1))

        after = sum(s.total_s for s in await db_client.presence_heatmap(cam, [mina], *whole))
        assert (folded, again) == (3, 0)
        assert after == pytest.approx(before) == pytest.approx(13.0)


class TestPaths:
    async def test_a_path_links_to_the_clip_it_overlaps(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        await db_client.create_recording(
            Recording(
                source_uuid=cam,
                event_uuid="evt-1",
                started_at=T0 + timedelta(seconds=10),
                ended_at=T0 + timedelta(seconds=70),
                status="ready",
            )
        )
        await db_client.record_presence(
            [],
            [
                _path(cam, mina, T0, T0 + timedelta(seconds=60)),
                _path(cam, mina, T0 + timedelta(hours=1), T0 + timedelta(hours=1, seconds=60)),
            ],
        )

        paths = await db_client.presence_paths(cam, [mina], T0, T0 + timedelta(hours=2))
        assert [p.event_uuid for p in paths] == [None, "evt-1"]
        assert paths[1].points[-1] == [60.0, 0.8, 0.9]

    async def test_aged_paths_are_pruned(self, db_client, cam, cat_tree):
        _, mina = cat_tree
        await db_client.record_presence(
            [],
            [
                _path(cam, mina, T0, T0 + timedelta(minutes=1)),
                _path(cam, mina, T0 + timedelta(days=40), T0 + timedelta(days=40, minutes=1)),
            ],
        )
        assert await db_client.prune_presence_paths(T0 + timedelta(days=1)) == 1
        remaining = await db_client.presence_paths(cam, [mina], T0, T0 + timedelta(days=60))
        assert len(remaining) == 1
