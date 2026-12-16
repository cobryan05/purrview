"""Cameras › Activity: what only a browser can show — the move warning and its position picker."""

import json
import re
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Page, expect

LABELS = [{"uuid": "mina", "name": "Mina", "color": "#fff", "parentUuid": None}]
SOURCE = {"uuid": "cam-1", "name": "Cat room", "typename": "FfmpegImageProvider", "params": {}}
PROFILE = {
    "uuid": "prof-1",
    "name": "Cat Watcher",
    "enabled": True,
    "trackerTypename": "IouTracker",
    "heatmapLabelUuidsJson": ["mina"],
    "heatmapIncludeDescendants": True,
    "sources": [{"uuid": "ps-1", "sourceUuid": "cam-1", "order": 0, "enabled": True}],
    "rules": [],
    "actions": [],
    "labelLifetimes": [],
}
# A 96×54 float32 grid, all zeros, base64'd; the warning does not depend on its contents.
EMPTY_GRID = "A" * (96 * 54 * 4 // 3 * 4)


def _pose(uuid, started, ended=None):
    return {
        "uuid": uuid,
        "sourceUuid": "cam-1",
        "startedAt": started,
        "endedAt": ended,
        "detectionJson": {},
        "mergedInto": None,
        "refs": [],
    }


def _segment(pose_uuid, total):
    return {"poseUuid": pose_uuid, "gridW": 96, "gridH": 54, "gridB64": EMPTY_GRID, "totalS": total}


def _mock(page: Page, poses, segments, paths=()):
    page.route(
        re.compile(r"/api/labels$"),
        lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps({"status": "success", "labels": LABELS})
        ),
    )
    page.route(
        re.compile(r"/api/sources/get"),
        lambda r: r.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({"status": "success", "sources": {"cam-1": SOURCE}}),
        ),
    )
    page.route(
        re.compile(r"/api/watch-profiles$"),
        lambda r: r.fulfill(
            status=200, content_type="application/json", body=json.dumps({"status": "success", "profiles": [PROFILE]})
        ),
    )

    def presence(route):
        url = route.request.url
        if "/summary" in url:
            body = {"status": "success", "rows": [{"sourceUuid": "cam-1", "labelUuid": "mina", "totalS": 3600}]}
        elif "/heatmap" in url:
            body = {"status": "success", "segments": segments, "poses": poses}
        elif "/paths" in url:
            body = {"status": "success", "paths": list(paths), "poses": poses}
        else:
            route.fulfill(status=404, body="")
            return
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route(re.compile(r"/api/presence/"), presence)


def _open(page: Page, base_url: str):
    page.goto(base_url)
    page.wait_for_load_state("networkidle")
    page.locator(".main-tab-button[data-tab='tab-nvr']").click()
    page.locator(".workspace-tab-button[data-tab='tab-nvr-activity']").click()
    expect(page.locator("[data-testid='activity-summary']")).to_contain_text("Mina on Cat room")


class TestCameraMoves:
    def test_a_camera_that_stayed_put_shows_no_warning(self, page: Page, base_url: str):
        _mock(page, [_pose("p1", "2026-12-01T00:00:00Z")], [_segment("p1", 3600)])
        _open(page, base_url)
        expect(page.locator("[data-testid='activity-moved-warning']")).to_have_count(0)

    def test_a_move_splits_the_view_and_picking_a_position_switches_the_map(self, page: Page, base_url: str):
        poses = [_pose("p1", "2026-12-01T00:00:00Z", "2026-12-05T18:00:00Z"), _pose("p2", "2026-12-05T18:00:00Z")]
        _mock(page, poses, [_segment("p1", 7200), _segment("p2", 1800)])
        _open(page, base_url)

        warning = page.locator("[data-testid='activity-moved-warning']")
        expect(warning).to_be_visible()
        chips = warning.locator("[data-testid='activity-pose']")
        expect(chips).to_have_count(2)
        # The newest position with data is shown first.
        expect(chips.nth(1)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("[data-testid='activity-summary']")).to_contain_text("30 min")
        # Only a later position can be a false move; the first has nothing to merge into.
        expect(warning.locator("[data-testid='activity-pose-dismiss']")).to_have_count(1)

        chips.nth(0).click()
        expect(
            page.locator("[data-testid='activity-moved-warning'] [data-testid='activity-pose']").nth(0)
        ).to_have_attribute("aria-pressed", "true")
        expect(page.locator("[data-testid='activity-summary']")).to_contain_text("2.0 h")

    def test_backfilled_history_is_ignored_once_a_verified_position_has_data(self, page: Page, base_url: str):
        _mock(page, [_pose("p1", "2026-12-08T00:00:00Z")], [_segment("", 5400), _segment("p1", 600)])
        _open(page, base_url)
        expect(page.locator("[data-testid='activity-summary']")).to_contain_text("10 min")
        expect(page.locator("[data-testid='activity-moved-warning']")).to_have_count(0)

    def test_backfilled_history_is_shown_when_it_is_all_there_is(self, page: Page, base_url: str):
        _mock(page, [_pose("p1", "2026-12-08T00:00:00Z")], [_segment("", 5400)])
        _open(page, base_url)
        expect(page.locator("[data-testid='activity-summary']")).to_contain_text("1.5 h")
        expect(page.locator("[data-testid='activity-moved-warning']")).to_have_count(0)


def _path(started):
    return {
        "poseUuid": "p1",
        "labelName": "Mina",
        "startedAt": started,
        "endedAt": started,
        "eventUuid": None,
        "points": [[0, 0.1, 0.5], [5, 0.2, 0.5]],
    }


class TestPathCap:
    def test_a_capped_path_list_says_where_it_cuts_off(self, page: Page, base_url: str):
        paths = [_path(f"2026-12-0{1 + i // 200}T10:00:00Z") for i in range(1000)][::-1]
        _mock(page, [_pose("p1", "2026-11-01T00:00:00Z")], [_segment("p1", 600)], paths)
        _open(page, base_url)
        expect(page.locator("[data-testid='activity-paths-capped']")).to_contain_text("Dec 1")

    def test_an_uncapped_path_list_has_no_cutoff_note(self, page: Page, base_url: str):
        _mock(page, [_pose("p1", "2026-11-01T00:00:00Z")], [_segment("p1", 600)], [_path("2026-12-05T10:00:00Z")])
        _open(page, base_url)
        expect(page.locator("[data-testid='activity-summary']")).to_contain_text("1 path")
        expect(page.locator("[data-testid='activity-paths-capped']")).to_have_count(0)
