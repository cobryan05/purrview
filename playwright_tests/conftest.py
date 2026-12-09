"""
Playwright test fixtures.

Run with:
    pytest tests/playwright/ -p no:xdist
(xdist is incompatible with session-scoped browser fixtures)
"""

import json
import socket
import threading
import time
from typing import Generator
from unittest.mock import MagicMock

import pytest
import uvicorn
from fastapi.responses import JSONResponse

from apps.helpers.training.collectorSpec import collector_params_schema
from playwright_tests.driver_health import abort_banner, is_dead_driver, report_says_dead_driver

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_label_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "labels": []})

    return handle


def _make_tag_mock():
    async def handle(path: str, request):
        # tags.js fetches /api/tags/list and expects {"tags": [...]}
        return JSONResponse(content={"tags": []})

    return handle


def _make_models_mock():
    async def handle(path: str, request):
        # This one handler stands in for the whole inference proxy, and `models`
        # is not the same shape at every path: GET /api/models (path "") is a
        # List[str] of model names, while the bulk class endpoints return a
        # dict keyed by model name. A dict at the list endpoint makes
        # shared/api/models.js die on `models.map is not a function`, which
        # takes down every screen that offers a model picker.
        models = [] if path.strip("/") == "" else {}
        return JSONResponse(content={"status": "success", "models": models})

    return handle


def _make_sources_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "sources": []})

    return handle


def _make_tasks_mock():
    async def handle(path: str, request):
        if path == "types/list":
            # ListTaskTypesResponse.types — `task_types` left the JS reading
            # `undefined` and failing with "taskTypes is not iterable".
            return JSONResponse(content={"status": "success", "types": []})
        if path == "types/status-schema":
            # Phase 3 status_schema() endpoint. Empty by default — callers
            # that need a specific schema override this route with page.route().
            return JSONResponse(content={"status": "success", "schemas": {}})
        if path == "instances/status-data":
            # Phase 3 per-instance status-data endpoint. Empty by default —
            # callers that need specific status-data override with page.route().
            return JSONResponse(content={"status": "success", "statusData": {}})
        if path == "instances/command":
            return JSONResponse(content={"status": "success", "message": "ok"})
        if path.startswith("configs/"):
            # GetTaskConfigResponse.configs is a {uuid: config} object, not a
            # list under `task_configs`.
            return JSONResponse(content={"status": "success", "configs": {}})
        if path.startswith("instances/"):
            return JSONResponse(content={"status": "success", "tasks": []})
        return JSONResponse(content={"status": "success"})

    return handle


def _make_datasets_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "datasets": []})

    return handle


def _make_model_configs_mock():
    async def handle(path: str, request):
        # The real endpoint returns `configs` (ListModelConfigsResponse), and
        # shared/api/modelConfigs.js reads `data.configs.map(...)` — the old
        # `model_configs` key made every screen that loads model shapes die on
        # "Cannot read properties of undefined (reading 'map')".
        return JSONResponse(content={"status": "success", "configs": []})

    return handle


def _make_model_groups_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "groups": []})

    return handle


def _make_filter_chains_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "chains": []})

    return handle


def _make_training_collectors_mock():
    """The Configuration landing counts collectors, and the Collectors pane fetches
    both the list and the params schema. Unmocked this proxy makes a REAL connection
    to db_server — the trap FILTER_CHAINS_PROXY fell into."""

    async def handle(path: str, request):
        if "schema" in path:
            return JSONResponse(content={"status": "success", "paramsSchema": collector_params_schema()})
        return JSONResponse(content={"status": "success", "collectors": []})

    return handle


def _make_preview_runs_mock():
    async def handle(path: str, request):
        # The review toolbar's "Previous Model Results" count fetches this on mount.
        # Tests that need actual runs override the route with page.route().
        return JSONResponse(content={"status": "success", "runs": []})

    return handle


def _make_watch_profiles_mock():
    """Watch is the landing tab, so the profile list, the tracker registry and the
    action schemas are all fetched before the first paint.

    Three paths, one proxy, so the handler keys on the path the way the watch-events
    one does. Unmocked, this is the FILTER_CHAINS_PROXY trap again: a real connection
    to db_server, which succeeds only where a live stack happens to be listening.
    """

    async def handle(path: str, request):
        if "trackers" in path:
            return JSONResponse(content={"status": "success", "trackers": []})
        if "actions" in path:
            return JSONResponse(content={"status": "success", "actions": []})
        return JSONResponse(content={"status": "success", "profiles": []})

    return handle


def _make_storage_mock():
    """Settings reads usage per bucket. The keys matter: storage.js reads each one
    with `?? {}`, so a missing key renders an empty card rather than throwing."""

    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "recordings": {}, "timelapse": {}, "thumbnailCache": {}})

    return handle


def _make_clip_repair_mock():
    """POST-only, and nothing fetches it on load — mocked so that the set of proxies
    left pointing at a live stack is empty rather than nearly empty."""

    async def handle(path: str, request):
        return JSONResponse(content={"status": "success"})

    return handle


def _make_watch_events_mock():
    """The NVR Events page fetches both the event list and its filter facets on mount.

    One handler for both, keyed on the path, because they share a proxy. Unmocked, this
    proxy makes a REAL connection to db_server — the same trap FILTER_CHAINS_PROXY fell
    into, where tests passed only while a live stack happened to be running.
    """

    async def handle(path: str, request):
        if "facets" in path:
            return JSONResponse(
                content={"status": "success", "rules": [], "subjects": [], "targets": [], "sources": []}
            )
        return JSONResponse(content={"status": "success", "events": [], "total": 0})

    return handle


def _make_event_blips_mock():
    """The event detail modal asks for one event's tracking findings whenever it opens.

    Mocked here for the reason spelled out on FILTER_CHAINS_PROXY below: unmocked, this
    proxy opens a real connection to db_server, so every test that opens an event would
    pass or fail on whether a live stack happened to be running.
    """

    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "blips": [], "total": 0})

    return handle


def _make_presence_mock():
    """The Activity tab's reads. Unmocked, the proxy would reach a real db_server."""

    async def handle(path: str, request):
        return JSONResponse(
            content={"status": "success", "segments": [], "paths": [], "poses": [], "rows": [], "pose": None}
        )

    return handle


def _make_recordings_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "recordings": [], "recording": None})

    return handle


def _make_settings_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "settings": {}})

    return handle


def _make_training_configs_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "configs": []})

    return handle


def _make_images_mock():
    async def handle(path: str, request):
        return JSONResponse(content={"status": "success", "images": [], "total": 0})

    return handle


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict) -> dict:
    """
    Disable GPU/hardware compositing for the headless browser.

    Without this, page.goto() deadlocks indefinitely in some sandboxed/
    containerized environments: all page resources finish loading (verified
    via request/response tracing) and the JS main thread throws no errors,
    but the browser's 'load' event never fires and the renderer stops
    responding even to trivial CDP calls. The hang goes away when the
    GPU process is disabled and rendering is forced onto SwiftShader
    (software) rather than left to negotiate hardware compositing, which
    points to a stuck handshake with the sandboxed GPU/compositor process
    rather than anything in this app's JS.
    """
    return {
        **browser_type_launch_args,
        "args": [
            *browser_type_launch_args.get("args", []),
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--use-gl=swiftshader",
        ],
    }


@pytest.fixture(scope="session")
def live_server() -> Generator[str, None, None]:
    """
    Spin up the image_tagging_server FastAPI app on a real port with all
    downstream proxies mocked out.  Returns the base URL, e.g.
    'http://127.0.0.1:54321'.
    """
    import apps.image_tagging_server.web as web_module
    from apps.image_tagging_server.manager import Manager
    from apps.image_tagging_server.web import WebApp

    # --- mock downstream API clients ---
    inf_api = MagicMock()
    inf_api.configuration.host = "http://inference:8001"
    tasks_api = MagicMock()
    tasks_api.configuration.host = "http://tasks:8002"
    db_api = MagicMock()
    db_api.configuration.host = "http://db:8003"

    manager = Manager(
        inference_api_client=inf_api,
        tasks_api_client=tasks_api,
        db_api_client=db_api,
        default_training_url="http://training:8005",
    )

    # --- patch all module-level proxy objects ---
    proxies_and_mocks = [
        ("IMAGE_PROXY", _make_images_mock()),
        ("LABEL_PROXY", _make_label_mock()),
        ("SOURCES_PROXY", _make_sources_mock()),
        ("TAG_PROXY", _make_tag_mock()),
        ("TASKS_PROXY", _make_tasks_mock()),
        ("DATASETS_PROXY", _make_datasets_mock()),
        ("MODEL_CONFIGS_PROXY", _make_model_configs_mock()),
        ("MODEL_GROUPS_PROXY", _make_model_groups_mock()),
        ("TRAINING_CONFIGS_PROXY", _make_training_configs_mock()),
        ("SETTINGS_PROXY", _make_settings_mock()),
        # Missed when filter chains landed: unmocked, this proxy makes a REAL
        # connection to the db service, so the two "no console errors" tests
        # passed only while a live stack happened to be running and failed with
        # httpx.ConnectError otherwise.
        ("FILTER_CHAINS_PROXY", _make_filter_chains_mock()),
        ("TRAINING_COLLECTORS_PROXY", _make_training_collectors_mock()),
        ("PREVIEW_RUNS_PROXY", _make_preview_runs_mock()),
        ("WATCH_EVENTS_PROXY", _make_watch_events_mock()),
        ("EVENT_BLIPS_PROXY", _make_event_blips_mock()),
        ("RECORDINGS_PROXY", _make_recordings_mock()),
        # Found by running this suite with no live stack behind it: the Watch tab
        # is the default, so these 500'd on load wherever db_server was absent.
        ("WATCH_PROFILES_PROXY", _make_watch_profiles_mock()),
        ("STORAGE_PROXY", _make_storage_mock()),
        ("CLIP_REPAIR_PROXY", _make_clip_repair_mock()),
        ("PRESENCE_PROXY", _make_presence_mock()),
    ]
    originals = []
    for attr, mock_fn in proxies_and_mocks:
        proxy_obj = getattr(web_module, attr)
        originals.append((proxy_obj, proxy_obj.handle_request))
        proxy_obj.handle_request = mock_fn

    # Prevent start() from rebuilding proxies (it reads from DB which isn't
    # reachable in tests, but still replaces the proxy instances we patched).
    async def _noop_start():
        pass

    manager.start = _noop_start

    # --- patch manager's dynamic proxies (inference + training) ---
    originals.append((manager.inference_proxy, manager.inference_proxy.handle_request))
    manager.inference_proxy.handle_request = _make_models_mock()
    originals.append((manager.training_proxy, manager.training_proxy.handle_request))
    manager.training_proxy.handle_request = _make_tasks_mock()

    # --- build and start the ASGI app ---
    web_app = WebApp(app_name="test", manager=manager)
    asgi_app = web_app.app()

    # Hand uvicorn the *bound socket*, not a port number. Binding port 0 and then
    # closing the socket to keep the number (the previous `_free_port()`) leaves the
    # port free to anyone between that close and uvicorn's bind, and
    # free for anyone — and every xdist worker starts its own server at roughly the
    # same moment. Two workers drawing the same number is rare enough to look like a
    # random infrastructure failure and presents as an unrelated-looking
    # "address already in use" in whichever file lost, or worse, one worker's browser
    # talking to another worker's app. Holding the socket open makes the port
    # unavailable to any other bind for the whole session.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    config = uvicorn.Config(app=asgi_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()

    # wait until the server is accepting connections
    while not server.started:
        time.sleep(0.05)

    base = f"http://127.0.0.1:{port}"
    yield base

    # --- teardown ---
    server.should_exit = True
    thread.join(timeout=5)
    sock.close()  # idempotent; uvicorn closes it too, but not if the thread hung

    for proxy_obj, original_fn in originals:
        proxy_obj.handle_request = original_fn


@pytest.fixture(scope="session")
def base_url(live_server: str) -> str:
    """Override pytest-playwright's base_url to point at our test server."""
    return live_server


# The mocked workspace is empty (no labels, no sources), which is exactly what
# makes the getting-started tour offer itself — every test would boot under a
# spotlight. The app's per-browser kill switch is set before any page script runs;
# a test that wants the tour clears it (see test_tour.py). Done in localStorage
# rather than by mocking `tour_state`, because tests that route `/api/settings/**`
# themselves would silently override that mock and get the tour back.
#
# The kill switch stops a tour auto-*starting*; it does not stop the one-time "there is a
# tour here" callout beside the ? button, which is a separate gate (helpButton.js reads
# `fabHintSeen` / `neverShow` from the tour state). That callout is an overlay, so it
# intercepts clicks on whatever it covers and fails an unrelated test with "subtree
# intercepts pointer events". Seeding the tour-state *cache* closes both gates with no
# request: readTourState() falls back to this key whenever `tour_state` is absent, which
# is every test that does not route /api/settings itself. test_tour.py clears both keys.
_TOUR_STATE_CACHE_KEY = "ww_tour_state"
_TOUR_STATE_SEEN = {
    "completed": [],
    "dismissed": [],
    "paused": [],
    "neverShow": True,
    "progress": {},
    "stack": [],
    "fabHintSeen": True,
}
_TOURS_OFF_SCRIPT = (
    "try { localStorage.setItem('ww_tours_auto', 'off'); "
    f"localStorage.setItem('{_TOUR_STATE_CACHE_KEY}', '{json.dumps(_TOUR_STATE_SEEN)}'); "
    "} catch (_) {}"
)


def _note_if_driver_died(exc: BaseException, where: str) -> None:
    """Say, once and loudly, that this worker's Playwright driver has gone.

    Only reports. The exception is still raised by the caller, and the *stop* is the
    controller's job — see `pytest_runtest_logreport` below, and `report_says_dead_driver`
    for why a worker must not try to exit the session itself.

    The banner is printed here rather than assembled on the controller because the
    memory reading has to be taken on the worker, in the moment: a run that has already
    collapsed has released whatever it was holding.
    """
    if not is_dead_driver(exc):
        return
    print(abort_banner(where, exc), flush=True)


# ---------------------------------------------------------------------------
# Stopping the run at the first dead driver, from the controller
# ---------------------------------------------------------------------------

_session = None


def pytest_sessionstart(session):
    """Stash the session so `pytest_runtest_logreport` can stop it.

    Both hooks run on the xdist *controller* as well as in each worker, and it is the
    controller's copy that matters: setting `shouldstop` there is what xdist's
    `loop_once` reads to shut every worker down gracefully — the same mechanism `-x`
    uses, as opposed to a worker killing itself mid-test.
    """
    global _session
    _session = session


def pytest_runtest_logreport(report):
    """Stop the run the first time any worker reports a dead driver.

    Checked on every report rather than only on setup, because the first sighting is
    routinely a *teardown* — in CI run 38898595092 it was `p.close()` on a test that had
    just passed, and only then did 1100 setups fail behind it.

    `shouldstop` rather than an exception: it lets the tests already in flight on the
    healthy workers finish and be reported, which is the difference between stopping a
    run and losing it.
    """
    if _session is None or getattr(_session, "shouldstop", False):
        return
    if report.passed or not report.longreprtext:
        return
    if not report_says_dead_driver(report.longreprtext):
        return
    _session.shouldstop = (
        f"Playwright driver died on the worker running {report.nodeid} "
        f"({report.when}); stopping rather than failing every remaining test "
        "identically — see FLAKY_TESTS.md"
    )


def _block_sse(page) -> None:
    """
    Intercept the two SSE endpoints so they return empty closed responses.

    Without this, EventSource connections to /api/notices/stream and
    /api/tasks/stream are kept open forever, preventing
    wait_for_load_state("networkidle") from ever resolving.
    """
    for pattern in ("**/api/notices/stream", "**/api/tasks/stream"):
        page.route(
            pattern,
            lambda route: route.fulfill(status=200, content_type="text/event-stream", body=""),
        )


@pytest.fixture(scope="module")
def shared_context(browser, browser_context_args):
    """One BrowserContext per module, so its HTTP and V8 caches outlive a single test.

    The SPA is served unbundled: one `page.goto` pulls ~205 separate ES modules, and on a
    cold context that costs ~1.6s — times the ~1500 tests that boot the app, which is
    essentially the whole suite's runtime. The same boot on a *new page in a warm context*
    costs ~0.54s. Measured: a fresh context gains nothing (1.62s/1.57s), and re-`goto`ing
    one page gains nothing either (1.64s/1.70s/1.69s) because `no-cache` makes a reload
    revalidate; only a new page over a warm cache is cheap.

    What makes this safe is that isolation here is page-scoped, not context-scoped: tests
    mock with `page.route`, and nothing in the suite uses `context.route`,
    `add_cookies`, `storage_state` or context-level init scripts. The two things that
    would leak — cookies and this origin's localStorage — are cleared per test below.
    """
    try:
        ctx = browser.new_context(**browser_context_args)
    except Exception as e:
        _note_if_driver_died(e, "shared_context setup (browser.new_context)")
        raise
    yield ctx
    try:
        ctx.close()
    except Exception as e:
        # The banner goes out — a teardown is routinely where the death is first seen —
        # but the run is not aborted from one. A context that cannot close because the
        # driver is gone has nothing left to leak, and the next setup will stop the run
        # anyway, having first let the other workers keep the results they already have.
        if is_dead_driver(e):
            print(abort_banner("shared_context teardown (ctx.close)", e), flush=True)
        raise


@pytest.fixture()
def page(shared_context, base_url):  # noqa: F811
    """
    Override pytest-playwright's page fixture to block SSE endpoints.
    All tests that receive a `page: Page` argument get this version.
    """
    # The exact call that failed 1100 times in CI run 38898595092, once per remaining
    # test on a worker whose driver had already exited.
    try:
        p = shared_context.new_page()
    except Exception as e:
        _note_if_driver_died(e, "page setup (shared_context.new_page)")
        raise
    p.add_init_script(_TOURS_OFF_SCRIPT)
    _block_sse(p)
    # -n auto runs many workers per host; under contention (many chromium
    # processes competing for CPU — see e.g. concurrent agent sessions) a
    # multi-await chain like the coverage-popup's stats fetch can occasionally
    # miss Playwright's 30s default, which is otherwise plenty for a mocked
    # network call. Widen the ceiling rather than the per-test wait so every
    # action/wait_for_selector on this page benefits, not just one call site.
    p.set_default_timeout(60000)
    yield p
    # State that outlives a page now that the context is shared. The HTTP cache
    # deliberately survives — it is the whole point — but cookies and this origin's
    # storage must not: test_hotkey_bindings reads DEFAULT_BINDINGS *because* storage is
    # empty. Cleared here rather than in an init script so a test that reloads to assert
    # its own persistence still sees what it wrote.
    try:
        p.evaluate("try { localStorage.clear(); sessionStorage.clear(); } catch (_) {}")
    except Exception:
        pass  # navigated away, closed, or never reached the origin
    try:
        p.close()
        shared_context.clear_cookies()
    except Exception as e:
        # The first sighting in run 38898595092 was exactly here, on `p.close()` — the
        # driver had already gone during the test that just passed. Named in the log for
        # that reason; the abort is left to the next setup, so a worker does not take
        # the run down over a page it was finished with anyway.
        if is_dead_driver(e):
            print(abort_banner("page teardown (p.close)", e), flush=True)
        raise


@pytest.fixture(scope="module")
def shared_page(browser, base_url):
    """
    A single pre-navigated page shared by every test in a module.

    Pure-logic tests that import an ES module and exercise a function don't
    need a fresh SPA reload each time — they build/tear down their own DOM.
    Reusing one page removes a full Konva/Pico/module re-init per test, which
    is the dominant cost of the Playwright suite. Tests using this fixture
    must clean up any DOM nodes they create, or rely on the autouse
    _canvas_dom_cleanup fixture below which removes fixed-position test
    containers after each test.
    """
    page = browser.new_page()
    page.add_init_script(_TOURS_OFF_SCRIPT)
    _block_sse(page)
    page.goto(base_url)
    yield page
    page.close()


@pytest.fixture(autouse=True)
def _canvas_dom_cleanup(request):
    """
    After each test that uses shared_page, remove any fixed-position div
    containers and context-menu elements that canvas/Konva tests create but
    don't tear down themselves.  This lets those tests share a single page
    (shared_page) instead of calling page.goto() on every test, eliminating
    the dominant startup cost of the Playwright suite.

    No-op for tests that don't use shared_page (the funcargs check guards it).
    """
    yield
    sp = request.node.funcargs.get("shared_page")
    if sp is not None:
        sp.evaluate(
            "document.querySelectorAll('body > div[style*=\"position:fixed\"]').forEach(d => d.remove());"
            "document.querySelectorAll('.ctx-menu').forEach(m => m.remove());"
        )


# ---------------------------------------------------------------------------
# Quarantine
# ---------------------------------------------------------------------------
#
# `@pytest.mark.quarantine("<why>")` takes a known-flaky test out of the default run.
#
# The point is not to hide failures, it is to stop paying for them twice: a flake that
# fails one run in three is rediscovered from scratch every time, and the cost of
# re-verifying it is far higher than the coverage it still provides. Every quarantined
# test has an entry in FLAKY_TESTS.md recording the verbatim failure, the observed
# frequency and the mechanism (or UNDIAGNOSED) — the marker's reason string points at it.
#
# Nothing is deleted and nothing is marked xfail: xfail would quietly start *passing*
# and tell no one. Run them deliberately with `--run-quarantined`, which is how you
# confirm a fix or sample a flake's real rate.
def pytest_addoption(parser):  # noqa: F811
    parser.addoption(
        "--run-quarantined",
        action="store_true",
        default=False,
        help="Also run tests marked @pytest.mark.quarantine (known flaky; see FLAKY_TESTS.md)",
    )


def pytest_collection_modifyitems(config, items):  # noqa: F811
    if config.getoption("--run-quarantined"):
        return
    for item in items:
        marker = item.get_closest_marker("quarantine")
        if marker is None:
            continue
        why = (marker.args[0] if marker.args else "known flaky") + " [FLAKY_TESTS.md]"
        item.add_marker(pytest.mark.skip(reason=f"quarantined: {why}"))
