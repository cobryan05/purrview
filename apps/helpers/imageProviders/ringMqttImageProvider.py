"""Ring camera image provider, fed by a ring-mqtt bridge.

A Ring camera is not a camera in the sense the rest of this app assumes. It is asleep
almost all of the time: there is no continuous stream to connect to, waking it costs
battery and cloud round-trips, and it only produces video when something asks it to.
Pointing `FfmpegImageProvider` at its RTSP URL "works", but it works by holding the
camera awake forever, which is the one thing a battery camera must not do.

So this provider has two tiers and moves between them:

* **Idle** — subscribe to ring-mqtt's ``snapshot/image`` topic. ring-mqtt publishes a
  full JPEG on an interval (90s by default) whether or not anyone is watching, and it
  does so from Ring's own cloud snapshot: the camera is not woken, and the frames cost
  us nothing at all. This is the tier a Ring source sits in essentially always.
* **Live** — publish ``stream/command`` and read the resulting RTSP stream at full
  frame rate through an inner `FfmpegImageProvider`, which brings the relay lease,
  the rewind buffer and reconnect handling with it.

Escalation to the live tier happens on either of two signals, both of which arrive
over MQTT:

* ``motion/state`` going ``ON`` — ring-mqtt's own motion event, free and pushed.
* ``stream/command`` being published — *anyone* deliberately asking for the stream,
  including this app's own UI button, Home Assistant, or a shell running
  ``mosquitto_pub``.

Note which topic that second one is. ``stream/state`` would be the obvious choice and
is the wrong one: it also reflects the RTSP server's own on-demand churn, which nobody
requested. On a live system all three cameras were observed cycling ``OFF``→``ON``
about every 20 seconds without a single MQTT command being sent, so a provider keyed
on state would hold the camera awake permanently while believing it was responding to
demand. A command is an intent; a state is not.

That second trigger is why there is no RPC into a running watcher anywhere in this
file. A live request is just a message on the broker, so the thing that wants video
(a UI button, an automation) publishes ``stream/command`` and every provider watching
that camera escalates on its own. The broker is already the integration bus; routing
the trigger through it means an externally-started stream is picked up identically to
one we started ourselves, rather than being a second code path that has to be kept in
agreement with the first.

De-escalation is time-based: the tier drops back to idle once nothing has re-triggered
it for `live_hold_s`. We only ever publish ``off`` for a stream *we* turned on — if
Home Assistant or Frigate is holding the camera up for its own reasons, that is not
ours to cancel.

**`live_hold_s` must stay small, and this is not a tuning preference.** A Ring camera
raises no motion events while a live capture is running, and reading its stream *is* a
live capture — so every extra second held is a second during which the camera cannot
report the next event. Holding "just a bit longer to be safe" is therefore
self-defeating: it buys tail footage of the event we already have by blinding the
camera to the one after it. Worse, it is silent — nothing errors, the stream is fine,
motion simply stops arriving.

The default (15s) matches what the deployment this was built against does elsewhere:
Home Assistant disables the Frigate camera 15s after motion clears. Two consumers on
one camera means it stays awake until *both* let go, so the slowest one sets the
blackout. Raising this above the other consumer's release time makes this provider the
one holding the camera down.

The relay releases correctly on our side — `release_lease` deletes the MediaMTX path
when the last holder lets go, which drops the RTSP connection and lets the camera
sleep. Note the path is created with ``sourceOnDemand: False``, so it pulls the source
the moment it exists: nothing is lazy here, and the only thing that ends the capture is
the release.
"""

import asyncio
import base64
import io
import json
import logging
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

from apps.helpers.logUtils import LOG_LEVEL
from apps.helpers.mqttClient import MqttClient
from apps.helpers.recordings.repairClip import REPAIR_CORRUPTION_DESCRIPTION

from .ffmpegImageProvider import FfmpegImageProvider
from .imageProvider import (
    ImageProvider,
    ImageProviderMetadata,
    ImageProviderType,
    ImageWithProviderMetadata,
)
from .Registry import register_image_provider

logging.basicConfig()
logger = logging.getLogger(__file__)
logger.setLevel(LOG_LEVEL)

#: ring-mqtt's default RTSP path suffixes. `_live` is the camera now; `_event` plays
#: back an already-recorded event from Ring's cloud.
LIVE_SUFFIX = "_live"


@register_image_provider()
class RingMqttImageProvider(ImageProvider):
    #: Snapshots are the idle tier's only source of frames and ring-mqtt publishes them
    #: on a slow interval (90s out of the box). The wait therefore has to be a large
    #: multiple of that interval, not the seconds-scale timeout a continuous stream
    #: would use — an idle Ring camera is *supposed* to be quiet, and treating a
    #: normal gap between snapshots as a failure would report a healthy camera as down
    #: on almost every read.
    #:
    #: A backstop rather than a deadline on the whole call: an escalation interrupts
    #: the idle wait and the next pass starts this timeout again, so the bound on how
    #: long a caller can be kept waiting is the caller's own (see the watcher's
    #: `_fetch_budget_s`), not this.
    IDLE_FRAME_TIMEOUT = 300.0

    #: Bound on the idle snapshot queue. Snapshots are minutes apart, so this only ever
    #: absorbs a burst (an interval snapshot landing next to a motion one); anything
    #: older than a couple of frames is of no use to a live consumer.
    QUEUE_SIZE = 2

    #: Floor on `live_snapshot_interval_s`, in seconds.
    MIN_LIVE_SNAPSHOT_INTERVAL_S = 30.0

    #: Seconds after `start()` before the first live-snapshot grab, giving ring-mqtt a
    #: chance to deliver a snapshot of its own first.
    LIVE_SNAPSHOT_STARTUP_GRACE_S = 15.0

    #: Seconds a single live-snapshot grab may take, connect included.
    LIVE_SNAPSHOT_TIMEOUT_S = 45.0

    # Injectable seams for tests — patched on the instance rather than on the global
    # modules, which are shared process-wide and unsafe to monkeypatch while other
    # tests run concurrently.
    _sleep = staticmethod(asyncio.sleep)
    _now = staticmethod(time.monotonic)

    @classmethod
    def provider_type(cls) -> ImageProviderType:
        """LIVE_STREAM, even though the idle tier behaves like a snapshot poller.

        The type picks the consumer's pacing, and of the two available answers only
        this one is safe in both tiers: a LIVE_STREAM consumer rate-limits itself,
        which an idle Ring source simply doesn't notice, whereas a LIVE_SNAPSHOT
        consumer polls on a slow interval and would throw away most of the frames of
        an escalated 20fps stream — exactly the ones we woke the camera to get.
        """
        return ImageProviderType.LIVE_STREAM

    @classmethod
    def ingest_tier(cls) -> str:
        """Deliberately understated as the in-RAM frame ring.

        This source's real answer is "it depends": while live it is a genuine RTSP
        stream in a MediaMTX path with recording, and while idle there is no
        continuous stream to record at all. `resolve_ingest_tier` is a pure function
        of class and params, so it cannot express a tier that changes at runtime.

        Given a forced choice, claiming the weaker tier is the only safe direction.
        The badge, the relay's path config and the watcher's clip backend are required
        never to disagree, and the camera is idle the overwhelming majority of the
        time — so "native" would be a promise of rewindable video that is usually
        untrue, while "ring" understates a capability we do briefly have. The inner
        `FfmpegImageProvider` resolves its own tier independently and still gets a
        proper recording path while live; this only affects what the UI claims.
        """
        return "ring"

    def __init__(
        self,
        broker_address: str,
        location_id: str,
        camera_id: str,
        broker_port: int = 1883,
        rtsp_host: str = "",
        rtsp_port: int = 8554,
        live_on_motion: bool = True,
        live_hold_s: float = 15.0,
        min_capture_interval: float = 0.0,
        repair_corruption: bool = False,
        snapshot_from_live: bool = False,
        live_snapshot_interval_s: float = 120.0,
    ):
        self._broker_address: str = broker_address
        self._broker_port: int = int(broker_port)
        self._location_id: str = location_id.strip()
        self._camera_id: str = camera_id.strip()
        # Defaults to the broker host: ring-mqtt serves its RTSP from the same process
        # that talks to the broker, so one host answers for both in every ordinary
        # deployment. Split only when the bridge is behind a different address than
        # the broker it publishes to.
        self._rtsp_host: str = (rtsp_host or broker_address).strip()
        self._rtsp_port: int = int(rtsp_port)
        self._live_on_motion: bool = bool(live_on_motion)
        self._live_hold_s: float = float(live_hold_s)
        #: See `FfmpegImageProvider.repair_corruption`. Read off this provider rather than
        #: off `_live_provider`: the flag has to answer while the camera is idle too, and
        #: the delegate only exists while it is live.
        self.repair_corruption: bool = bool(repair_corruption)
        #: Grab an idle-tier frame from the live stream when ring-mqtt has published no
        #: snapshot for `live_snapshot_interval_s`.
        self._snapshot_from_live: bool = bool(snapshot_from_live)
        self._live_snapshot_interval_s: float = max(float(live_snapshot_interval_s), self.MIN_LIVE_SNAPSHOT_INTERVAL_S)
        self._live_snapshot_task: Optional[asyncio.Task] = None
        #: Monotonic time the live tier last came down; counts as a fresh frame for the
        #: live-snapshot fallback. None if it has not been live.
        self._last_live_at: Optional[float] = None
        #: Monotonic time `start()` first ran. None before then.
        self._started_at: Optional[float] = None

        self._min_capture_interval: float = min_capture_interval
        self.min_capture_interval: float = min_capture_interval

        self._base: str = f"ring/{self._location_id}/camera/{self._camera_id}"
        self._mqtt_client: Optional[MqttClient] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribed: bool = False

        self._snapshot_queue: asyncio.Queue = asyncio.Queue(maxsize=self.QUEUE_SIZE)
        #: Pacing state for `min_capture_interval`, mirroring UrlImageProvider.
        self._next_capture_time: float = 0.0
        #: When the last snapshot arrived, and the cadence learned from consecutive
        #: arrivals. Measured rather than configured: ring-mqtt's snapshot interval is
        #: a setting on the bridge (`snapshot_interval/command`), so any constant here
        #: would silently rot the moment someone changed it there.
        self._last_snapshot_at: Optional[float] = None
        self._snapshot_cadence_s: Optional[float] = None
        self._frame_idx: int = 0

        #: The live tier's reader. Built on escalation, torn down on de-escalation, so
        #: an idle source holds no ffmpeg process and no relay lease.
        self._live_provider: Optional[FfmpegImageProvider] = None
        #: Monotonic deadline after which the live tier drops back to idle. Pushed
        #: forward by every fresh trigger.
        self._live_until: float = 0.0
        #: True only when *we* published `on`. Gates whether we may publish `off`:
        #: a stream someone else is holding up is not ours to cancel.
        self._we_requested_live: bool = False
        #: ring-mqtt's own view of the stream, from `stream/state`.
        self._stream_state_on: bool = False
        #: Set by the broker thread when a trigger arrives, so the async side can pick
        #: it up without the broker thread having to touch the event loop.
        self._escalate_requested: bool = False
        #: Raised alongside the flag above to interrupt an idle-tier wait. The flag
        #: alone is only read at the top of `getNextImage`, and an idle camera spends
        #: nearly all of its time blocked *inside* that call waiting on the snapshot
        #: queue — so without this a trigger did not act until the next cloud snapshot
        #: (30-90 s) had already arrived.
        self._escalate_event: asyncio.Event = asyncio.Event()
        #: Whether ring-mqtt currently reports an active motion event. While true the
        #: live tier is held open regardless of `_live_until`, so the bridge's
        #: `motion_duration` decides the event's length rather than our hold setting.
        self._motion_active: bool = False
        #: Serialises escalate/de-escalate so two triggers landing together cannot
        #: build two ffmpeg readers (and two relay leases) for one camera.
        self._tier_lock: Optional[asyncio.Lock] = None
        self._fps_ceiling: float = 0.0

    def __repr__(self):
        tier = "live" if self._live_provider is not None else "idle"
        return f"RingMqttImageProvider [{self._camera_id} ({tier})]"

    @property
    def is_live(self) -> bool:
        """Whether the frame this provider is about to hand back came off the live tier.

        `StreamWatcherTask._push_to_ring` reads this to tag idle-tier snapshots when
        feeding the frame ring — see `FrameRing._sticky_recent`.
        """
        return self._live_provider is not None

    @property
    def buffered(self) -> bool:
        """Whether there is a rewind buffer to cut a clip out of *right now*.

        A property rather than an attribute because the answer changes with the tier:
        the live reader arms a recording MediaMTX path, the idle tier has none. Readers
        must therefore re-read this per frame rather than adopt it once at startup, or
        a camera that was idle when the watcher booted is described as unbuffered for
        the whole run.
        """
        return bool(self._live_provider is not None and self._live_provider.buffered)

    @property
    def retention_s(self) -> float:
        """Seconds of rewind the relay armed for the live tier; 0 while idle."""
        return float(self._live_provider.retention_s) if self._live_provider is not None else 0.0

    @property
    def relay_path(self) -> str:
        """The live tier's MediaMTX path, or "" while idle.

        Releasing the lease deletes the path config, and the playback server then
        refuses the name even though the segments are still on disk. So this going
        empty is the deadline for cutting anything out of the buffer, not merely a
        change of tier.
        """
        return self._live_provider.relay_path if self._live_provider is not None else ""

    @property
    def ingest_tier_name(self) -> str:
        """Always `"ring"`, including while live.

        The UI badge keys the "snapshots, low fps" wording off this, and the tier a
        Ring camera spends almost all its time in is the idle one. Reporting `ffmpeg`
        for the duration of an escalation would make the badge flicker between two
        descriptions of one camera.
        """
        return "ring"

    @property
    def live_url(self) -> str:
        return f"rtsp://{self._rtsp_host}:{self._rtsp_port}/{self._camera_id}{LIVE_SUFFIX}"

    ################################################################################
    # Lifecycle
    ################################################################################

    async def start(self) -> None:
        """Connect to the broker and subscribe to the camera's topics.

        Idempotent, and the only place the event loop is captured. Providers are
        constructed off the loop — `SourceHelper.get_image_provider` is a blocking DB
        call every caller hands to a worker thread — so `get_running_loop()` in
        `__init__` would raise on a worker thread and make the source impossible to
        open at all.
        """
        self._loop = asyncio.get_running_loop()
        if self._tier_lock is None:
            self._tier_lock = asyncio.Lock()
        if self._mqtt_client is None:
            # Connecting blocks (five retries, two seconds apart), so it goes to a
            # thread rather than stalling the loop of a watcher servicing other cameras.
            self._mqtt_client = await asyncio.to_thread(MqttClient, self._broker_address, "/", self._broker_port)
            self._subscribed = False
        if not self._subscribed:
            self._mqtt_client.subscribe(f"{self._base}/snapshot/image", self._on_snapshot, absoluteTopic=True)
            self._mqtt_client.subscribe(f"{self._base}/motion/state", self._on_motion, absoluteTopic=True)
            self._mqtt_client.subscribe(f"{self._base}/stream/state", self._on_stream_state, absoluteTopic=True)
            self._mqtt_client.subscribe(f"{self._base}/stream/command", self._on_stream_command, absoluteTopic=True)
            self._subscribed = True
        if self._started_at is None:
            self._started_at = self._now()
        if self._snapshot_from_live and self._live_snapshot_task is None:
            self._live_snapshot_task = asyncio.get_running_loop().create_task(self._live_snapshot_loop())

    async def stop(self) -> None:
        """Release everything, and put the camera back to sleep if we woke it."""
        if self._live_snapshot_task is not None:
            task, self._live_snapshot_task = self._live_snapshot_task, None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Live-snapshot loop for %s ended with an error", self._camera_id, exc_info=True)
        await self._deescalate()
        if self._mqtt_client is not None:
            for suffix in ("snapshot/image", "motion/state", "stream/state", "stream/command"):
                try:
                    self._mqtt_client.unsubscribe(f"{self._base}/{suffix}")
                except Exception:
                    # Unsubscribing a topic that was never subscribed (a partially
                    # failed start) must not mask the caller's own teardown.
                    logger.debug("Could not unsubscribe %s/%s", self._base, suffix, exc_info=True)
            self._mqtt_client.disconnect()
            self._mqtt_client = None
        self._subscribed = False
        # Cleared so a reconnect() — which is stop() then start() — cannot inherit a
        # stale "motion is running" flag and hold the next session live forever.
        self._motion_active = False
        # A snapshot delivered after this point has no loop to be posted to.
        self._loop = None

    def is_ready(self) -> bool:
        """Ready as soon as the broker subscription exists.

        Notably *not* gated on the live tier being up: the idle tier can serve frames
        on its own, and a camera that is merely asleep is working exactly as intended.
        """
        return self._subscribed

    def is_connecting(self) -> bool:
        """Only the live tier can be mid-connect; the idle tier is either up or not."""
        return self._live_provider is not None and self._live_provider.is_connecting()

    #: What to promise while the live reader is still coming up. Measured cold-start to
    #: first frame is ~8.5s through the relay; this is generous enough that a normal
    #: connect never looks like a stall.
    CONNECT_EXPECTATION_S = 30.0

    #: Fallback cadence before enough snapshots have arrived to measure one.
    #: ring-mqtt's documented default is 90s; the deployment this was built against
    #: runs 30s. Assume the slower of the two — guessing fast reports a healthy camera
    #: as overdue, guessing slow only delays a real complaint.
    ASSUMED_SNAPSHOT_CADENCE_S = 90.0

    #: Multiplier on the snapshot cadence before the next frame is "expected". Ring's
    #: interval is not tightly periodic and a cloud snapshot can slip a cycle, so a
    #: deadline at exactly one cadence would cry wolf routinely.
    CADENCE_SLACK = 2.0

    def next_frame_expected_by(self) -> Optional[float]:
        """When the next frame should have arrived, given the tier we are in now.

        Three different answers, which is the whole reason this is a deadline and not
        an interval:

        * **live** — frames arrive at stream rate, so anything beyond a couple of
          seconds is a genuine stall worth noticing quickly.
        * **connecting** — neither tier is producing. Not a stall; just wait.
        * **idle** — the next cloud snapshot, from the cadence measured off the
          bridge, with slack.
        """
        now = self._now()
        if self._live_provider is not None:
            if self._live_provider.is_connecting():
                return now + self.CONNECT_EXPECTATION_S
            return now + 2.0
        cadence = self._snapshot_cadence_s or self.ASSUMED_SNAPSHOT_CADENCE_S
        if self._snapshot_from_live:
            cadence = max(cadence, self._live_snapshot_interval_s + self.LIVE_SNAPSHOT_TIMEOUT_S)
        base = self._last_snapshot_at if self._last_snapshot_at is not None else now
        deadline = base + cadence * self.CADENCE_SLACK
        # Never hand back a deadline already in the past: a consumer deriving a wait
        # budget from it would get zero and time out instantly on a source that is
        # merely overdue.
        return max(deadline, now + cadence)

    def set_source_fps_ceiling(self, fps: float) -> None:
        """Remembered, and applied to each live reader as it is built.

        Stored rather than forwarded immediately because the reader that will honour
        it usually does not exist yet — the camera is asleep when a consumer sets its
        ceiling, and the ffmpeg reader is only spawned on escalation.
        """
        self._fps_ceiling = fps
        if self._live_provider is not None:
            self._live_provider.set_source_fps_ceiling(fps)

    ################################################################################
    # MQTT callbacks — all of these run on the broker's thread
    ################################################################################

    def _on_snapshot(self, mqtt_msg) -> None:
        """Decode a published JPEG and queue it as the idle tier's next frame."""
        try:
            loop = self._loop
            if loop is None:
                # Reachable only if the subscription outlives the loop it was bound to
                # (i.e. after stop()). Dropping is right: nothing is waiting.
                logger.debug("Dropping a Ring snapshot received while no event loop is bound")
                return
            raw = mqtt_msg.payload
            frame = self._decode_jpeg(raw)
            self._note_snapshot_arrival()
            asyncio.run_coroutine_threadsafe(self._offer_snapshot(frame, raw), loop)
        except Exception:
            logger.error("Failed to decode a Ring snapshot", exc_info=True)

    @staticmethod
    def _decode_jpeg(raw: bytes) -> np.ndarray:
        """Decode an RGB JPEG into the BGR array the rest of the app expects.

        A missed RGB→BGR swap is silent: nothing downstream can tell, and it shows up
        only as worse detections.
        """
        image = Image.open(io.BytesIO(raw))
        return np.array(image.convert("RGB"))[..., ::-1]

    def _on_motion(self, mqtt_msg) -> None:
        """Escalate for as long as ring-mqtt says the motion event is running.

        Ring holds `motion/state` ON for a fixed window after the event starts —
        180s by default, and tunable at the bridge via `motion_duration/command`. So
        the event's length is ring-mqtt's to decide, not ours, and a provider that
        escalated for its own `live_hold_s` instead would cut every event short the
        moment that setting was the smaller of the two (which it is, by default:
        120s against 180s). Tracking the flag rather than starting a fixed timer
        means the bridge's setting is honoured without being duplicated here.

        `live_hold_s` still applies, but as a *grace period after* the event ends,
        which is what it is useful for: motion clearing does not mean the subject has
        left the frame.
        """
        if not self._live_on_motion:
            return
        on = mqtt_msg.payload.decode(errors="replace").strip().upper() == "ON"
        self._motion_active = on
        if on:
            logger.info("Ring camera %s reported motion; escalating to live", self._camera_id)
            self._request_escalation()
        else:
            # Start the grace period from the moment motion cleared, not from the
            # moment it began.
            self._live_until = self._now() + self._live_hold_s

    def _on_stream_state(self, mqtt_msg) -> None:
        """Track whether ring-mqtt currently has a stream up. Never a trigger.

        It is tempting to escalate here — an `OFF`→`ON` transition looks exactly like
        "somebody wants video". It isn't. `stream/state` also reflects the RTSP
        server's own on-demand churn, which is not a request by anyone: measured on a
        live system, all three cameras cycled `OFF`→`ON` roughly every 20 seconds
        (~70 transitions per camera in 14 minutes) with no MQTT command involved at
        all. Escalating on that would wake the camera and run inference on a full-rate
        1080p stream for `live_hold_s` out of every 20 seconds, forever, without
        anybody having asked for a single frame.

        So state is recorded and nothing more; `_on_stream_command` is the trigger.
        """
        self._stream_state_on = mqtt_msg.payload.decode(errors="replace").strip().upper() == "ON"

    def _on_stream_command(self, mqtt_msg) -> None:
        """Escalate when *someone deliberately asks* for this camera's stream.

        This is what makes an external trigger work without any RPC into this process:
        a UI button (or Home Assistant, or `mosquitto_pub`) publishes `stream/command`,
        and every provider watching this camera picks the request up here. A stream
        someone else started is therefore joined rather than duplicated.

        The command topic rather than the state topic precisely because a command is
        an *intent*, and only ever published by something that wants video. Over 15
        minutes of the on-demand churn described above, not one `stream/command`
        message was published — so this discriminates the two cases exactly.

        Only `on` is acted on. An `off` from someone else is deliberately ignored: the
        live window is ours to end, and honouring another consumer's `off` would let
        one client cut short a stream another is mid-way through reading. The hold
        timer is what returns us to idle.
        """
        command = mqtt_msg.payload.decode(errors="replace").strip().lower()
        if command.startswith("on"):
            logger.info("Ring camera %s stream requested; escalating to live", self._camera_id)
            self._request_escalation()

    def _request_escalation(self) -> None:
        """Flag a trigger from the broker thread and extend the live window.

        A flag rather than a task: this runs on paho's thread, and the escalation
        itself has to happen on the event loop. `getNextImage` picks the flag up on
        its next pass, which is also the only place that knows whether the caller
        actually still wants frames.
        """
        self._escalate_requested = True
        self._live_until = self._now() + self._live_hold_s
        self._wake_for_escalation()

    def _wake_for_escalation(self) -> None:
        """Interrupt an in-progress idle wait so the trigger is served now.

        Safe from paho's thread: the event belongs to the capture loop, so it is set
        through `call_soon_threadsafe`. With no loop bound there is nothing to set it
        on — `stop()` drops the loop while a reader can still be parked on the event,
        and `Event.set()` off-loop would reach that waiter without the loop's wakeup —
        so the flag is left to stand on its own, which is all it has to do.
        """
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._escalate_event.set)
        except RuntimeError:
            # The loop closed between the check and the call; the flag still stands.
            pass

    def hold_live(self) -> None:
        """Extend the live window, for a consumer that knows something this provider
        cannot: an event is still open.

        Motion clearing does not end an event — hysteresis, a dwell and `min_duration`
        all outlast it — and de-escalation deletes the MediaMTX path config, after which
        the playback server refuses the path and the event's own footage is unreachable
        even though its segments are still in /buffer.

        Deliberately not `request_live`, which publishes `stream/command`. A caller
        holding a window open re-states it every frame, and `_on_stream_command` is the
        one topic that distinguishes a deliberate request for video from the RTSP
        server's own on-demand churn — republishing at frame rate would drown exactly
        the signal every other consumer of this camera escalates on.
        """
        self._request_escalation()

    def _note_snapshot_arrival(self) -> None:
        """Learn the bridge's snapshot cadence from consecutive arrivals.

        Runs on the broker thread. Uses the max of the observed gaps rather than the
        latest one, because a motion event injects an out-of-band snapshot
        (`attributes.type` flips to "motion") that is far closer to its predecessor
        than the interval — taking the newest gap would teach us a cadence of two
        seconds and then report a perfectly healthy idle camera as overdue.
        """
        now = self._now()
        previous, self._last_snapshot_at = self._last_snapshot_at, now
        if previous is None:
            return
        gap = now - previous
        if gap <= 0:
            return
        if self._snapshot_cadence_s is None or gap > self._snapshot_cadence_s:
            self._snapshot_cadence_s = gap

    async def _offer_snapshot(self, frame: np.ndarray, raw: bytes) -> None:
        """Queue a snapshot, discarding the oldest if the consumer has fallen behind."""
        while self._snapshot_queue.full():
            try:
                self._snapshot_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._snapshot_queue.put_nowait((frame, raw))

    ################################################################################
    # Live-snapshot fallback
    ################################################################################

    def _live_snapshot_due_at(self) -> float:
        """Monotonic time the next live-snapshot grab is due.

        One interval after the newest idle-tier frame or live-tier exit, so a camera
        whose ring-mqtt snapshots are arriving is never grabbed from.
        """
        recent = [t for t in (self._last_snapshot_at, self._last_live_at) if t is not None]
        if recent:
            return max(recent) + self._live_snapshot_interval_s
        started = self._started_at if self._started_at is not None else self._now()
        return started + self.LIVE_SNAPSHOT_STARTUP_GRACE_S

    async def _live_snapshot_loop(self) -> None:
        """Grab a frame off the live stream whenever ring-mqtt's snapshots go stale."""
        while True:
            wait_s = self._live_snapshot_due_at() - self._now()
            if wait_s > 0:
                await self._sleep(wait_s)
                continue
            if self._live_provider is not None or self._motion_active:
                # The live tier is producing frames (or about to); try again one
                # interval after it ends.
                self._last_live_at = self._now()
                continue
            raw = await self._grab_live_jpeg()
            if raw is None:
                # Back off a full interval rather than retrying a dead stream at once.
                self._last_live_at = self._now()
                continue
            try:
                frame = self._decode_jpeg(raw)
            except Exception:
                logger.error("Failed to decode a live snapshot from %s", self._camera_id, exc_info=True)
                self._last_live_at = self._now()
                continue
            self._note_snapshot_arrival()
            await self._offer_snapshot(frame, raw)

    async def _grab_live_jpeg(self) -> Optional[bytes]:
        """One JPEG from the camera's live RTSP path, or None on failure.

        Reads ring-mqtt's RTSP directly rather than through the relay, and does not
        publish `stream/command`: that topic is the escalation trigger for every
        provider watching this camera, including this one.
        """
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-rtsp_transport",
            "tcp",
            "-i",
            self.live_url,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ]
        started = self._now()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
        except Exception:
            logger.error("Could not launch ffmpeg for a live snapshot of %s", self._camera_id, exc_info=True)
            return None
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.LIVE_SNAPSHOT_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("Live snapshot of %s timed out after %.0fs", self._camera_id, self.LIVE_SNAPSHOT_TIMEOUT_S)
            return None
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode != 0 or stdout[:2] != b"\xff\xd8":
            logger.warning(
                "Live snapshot of %s failed (rc=%s): %s",
                self._camera_id,
                proc.returncode,
                stderr.decode(errors="replace").strip()[-300:],
            )
            return None
        logger.info("Took a live snapshot of %s in %.1fs", self._camera_id, self._now() - started)
        return stdout

    ################################################################################
    # Tier transitions
    ################################################################################

    async def request_live(self, hold_s: Optional[float] = None) -> None:
        """Wake the camera and hold it live for `hold_s` (default `live_hold_s`).

        The externally callable trigger. Publishing the command is enough on its own —
        `_on_stream_state` will see ring-mqtt acknowledge it — but the window is
        extended here too so that a request for a stream that is *already* up still
        keeps it up.
        """
        self._live_until = self._now() + (hold_s if hold_s is not None else self._live_hold_s)
        self._escalate_requested = True
        await self._publish_stream_command("on")
        self._we_requested_live = True
        # Last, after the write above. The wake resumes a reader parked in the idle
        # tier, which escalates — and an escalation that fails to open the stream
        # retracts the claim, clearing `_we_requested_live`. Waking any earlier runs
        # that inside the publish await, so this method's own write lands on top of
        # the retraction and leaves the camera recorded as held awake by us after we
        # have already published `off`.
        self._wake_for_escalation()

    async def release_live(self) -> None:
        """Give up the caller's claim on the live tier.

        Immediate unless ring-mqtt still says motion is running, in which case only the
        hold is dropped and the tier comes down through the ordinary expiry path in
        `getNextImage` once motion clears. Tearing it down here would cut an event's
        recording back to 30–90 s snapshots half way through, which is exactly what the
        `_motion_active` gate on that path exists to prevent.
        """
        self._live_until = 0.0
        if self._motion_active:
            return
        await self._deescalate()

    async def _publish_stream_command(self, command: str) -> None:
        if self._mqtt_client is None:
            return
        try:
            await asyncio.to_thread(
                self._mqtt_client.publish,
                f"{self._base}/stream/command",
                command,
                False,
                True,
            )
        except Exception:
            logger.error("Failed to publish stream/%s for %s", command, self._camera_id, exc_info=True)

    async def _escalate(self) -> None:
        """Bring the live tier up: ask ring-mqtt for the stream, then read it.

        Note what this deliberately does *not* do: wait for `stream/state` to confirm
        the camera is up before connecting. That gate looks obvious and is wrong.
        `stream/state` is published non-retained and only *on change*, so a provider
        that escalates while the stream is already running — which is the common case,
        since Home Assistant, Frigate or another watcher may already be holding this
        camera — receives no message at all and would time out waiting for news about
        a stream it could have read immediately.

        Connecting to the RTSP path is itself the on-demand trigger (ring-mqtt's RTSP
        server runs a script on first reader that starts the stream), so simply
        attempting the read is both the wake-up and the test of whether it worked.
        `stream/state` is left as an opportunistic *reason* to escalate, never as a
        precondition for doing so.
        """
        assert self._tier_lock is not None
        async with self._tier_lock:
            if self._live_provider is not None:
                return
            # Best-effort statement of intent. The RTSP connect below would wake the
            # camera on its own, but going through the documented command topic is
            # what makes `stream/state` reflect our claim, so anything else watching
            # this camera can see it.
            await self._publish_stream_command("on")
            self._we_requested_live = True

            provider = FfmpegImageProvider(self.live_url, loop=True, rtsp_relay=True)
            if self.source_name:
                provider.set_source_identity(self.source_name, self.source_uuid)
            if self._fps_ceiling > 0:
                provider.set_source_fps_ceiling(self._fps_ceiling)
            try:
                await provider.start()
            except Exception:
                # A failed start has already handed back any relay lease it took — but
                # the `on` published above is still outstanding, and nothing else will
                # ever retract it: the de-escalation check in getNextImage() is gated on
                # `_live_provider is not None`, which a failed start leaves as None. The
                # camera would then be held awake with no reader attached until the task
                # stopped, and an awake Ring camera raises no motion events. So withdraw
                # our own claim here.
                logger.error("Could not open the live stream for %s", self._camera_id, exc_info=True)
                if self._we_requested_live:
                    await self._publish_stream_command("off")
                    self._we_requested_live = False
                return
            self._live_provider = provider
            logger.info("Ring camera %s is live at %s", self._camera_id, self.live_url)

    async def _deescalate(self) -> None:
        """Tear the live tier down and let the camera sleep."""
        assert self._tier_lock is not None or self._live_provider is None
        if self._tier_lock is None:
            return
        async with self._tier_lock:
            if self._live_provider is not None:
                provider, self._live_provider = self._live_provider, None
                self._last_live_at = self._now()
                try:
                    await provider.stop()
                except Exception:
                    logger.error("Failed to stop the live reader for %s", self._camera_id, exc_info=True)
            if self._we_requested_live:
                # Only ours to cancel — we never publish `off` for a stream we did not
                # ask for. This is safe even when something else is also watching:
                # ring-mqtt's RTSP server re-triggers on demand for any remaining
                # reader, so `off` releases our claim rather than cutting anyone's
                # video (observed directly — a stream with another reader attached
                # returns to `active` about a second after being told to stop).
                await self._publish_stream_command("off")
                self._we_requested_live = False

    ################################################################################
    # Frames
    ################################################################################

    async def getNextImage(self) -> Optional[ImageWithProviderMetadata]:
        """Return the next frame from whichever tier is currently appropriate."""
        if self._loop is None:
            # A caller that skipped start() still gets frames rather than silence.
            await self.start()

        # Self-pace exactly as UrlImageProvider does. This matters most on the live
        # tier: without it an escalated camera hands the caller ~20fps of 1080p, and
        # a collector wanting a frame every few seconds gets a flood.
        if self._min_capture_interval > 0:
            now = self._now()
            if now < self._next_capture_time:
                await self._sleep(self._next_capture_time - now)
            self._next_capture_time = self._now() + self._min_capture_interval

        # Looped because the idle wait below gives up as soon as a trigger lands, and
        # the escalation it asked for is decided at the top of this block.
        while True:
            if self._escalate_requested:
                self._escalate_requested = False
                self._escalate_event.clear()
                await self._escalate()
            elif self._live_provider is not None and not self._motion_active and self._now() >= self._live_until:
                # `_motion_active` gates this so an event that outlasts `live_hold_s` is
                # not cut off half way through — the grace period only starts once
                # ring-mqtt says the motion has actually stopped.
                logger.info("Ring camera %s live window expired; returning to snapshots", self._camera_id)
                await self._deescalate()

            if self._live_provider is not None:
                try:
                    return await self._live_provider.getNextImage()
                except Exception:
                    # The live reader failing is not the source failing: the idle tier is
                    # still perfectly good, and dropping back to it keeps the camera
                    # producing frames instead of reporting a dead source.
                    logger.warning("Live read failed for %s; falling back to snapshots", self._camera_id, exc_info=True)
                    await self._deescalate()

            snapshot = await self._next_snapshot()
            if snapshot is not None:
                return snapshot

    @property
    def _idle_frame_timeout_s(self) -> float:
        """Seconds the idle tier waits for a frame before raising.

        With the live-snapshot fallback on, covers two grab intervals plus their grabs.
        """
        if not self._snapshot_from_live:
            return self.IDLE_FRAME_TIMEOUT
        return max(self.IDLE_FRAME_TIMEOUT, 2 * (self._live_snapshot_interval_s + self.LIVE_SNAPSHOT_TIMEOUT_S))

    async def _next_snapshot(self) -> Optional[ImageWithProviderMetadata]:
        """The next cloud snapshot, or None if a live trigger arrived while waiting.

        The early return is what makes "go live" immediate. ring-mqtt publishes a
        snapshot every 30-90 s, and a wait that only ever ended on the queue meant a
        request landing just after one arrived was not acted on until the next.
        """
        getter = asyncio.ensure_future(self._snapshot_queue.get())
        waiter = asyncio.ensure_future(self._escalate_event.wait())
        try:
            done, _ = await asyncio.wait(
                (getter, waiter), timeout=self._idle_frame_timeout_s, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            waiter.cancel()
            if not getter.done():
                # Queue.get re-wakes the next getter when cancelled, so the item it was
                # about to take stays in the queue for the following pass.
                getter.cancel()
        if getter.done() and not getter.cancelled():
            frame, raw = getter.result()
        elif waiter in done:
            # The flag is always set before the event, so an event without one is a
            # stale set left by an escalation that has already been served. Clearing
            # it here stops the caller spinning on a wait that ends instantly.
            if not self._escalate_requested:
                self._escalate_event.clear()
            return None
        else:
            raise TimeoutError(
                f"No snapshot from Ring camera {self._camera_id} within {self._idle_frame_timeout_s:.0f}s"
            )

        frame_idx = self._frame_idx
        self._frame_idx += 1
        provided = ImageWithProviderMetadata(
            frame,
            metadata=ImageProviderMetadata(
                source=self.source_name,
                frame_idx=frame_idx,
                additional_info={"tier": "snapshot", "cameraId": self._camera_id},
            ),
        )
        # Keep the camera's own JPEG rather than re-encoding the decoded array. This is
        # the full-resolution image Ring produced; passing it on is what makes a clip
        # built from snapshots full-res, and it saves an encode for any consumer that
        # wanted JPEG anyway.
        if raw[:2] == b"\xff\xd8":
            provided.encoded_b64 = json.dumps(
                {"format": "jpeg", "metadata": {}, "data": base64.b64encode(raw).decode("ascii")}
            )
        return provided

    ################################################################################
    # Schema
    ################################################################################

    @classmethod
    def params_schema(cls) -> dict[str, dict[str, Any]]:
        return {
            "broker_address": {
                "type": "string",
                "label": "Broker Address",
                "required": True,
                "description": "Address of the MQTT broker ring-mqtt publishes to",
            },
            "broker_port": {
                "type": "int",
                "label": "Broker Port",
                "default": 1883,
                "required": False,
                "description": "MQTT broker port",
            },
            "location_id": {
                "type": "string",
                "label": "Ring Location ID",
                "required": True,
                "description": "The UUID in ring/<location>/camera/... — one per Ring location",
            },
            "camera_id": {
                "type": "string",
                "label": "Camera ID",
                "required": True,
                "description": "The camera's ring-mqtt device id, e.g. 9c7613f4632d",
            },
            "rtsp_host": {
                "type": "string",
                "label": "RTSP Host",
                "required": False,
                "description": "Host serving ring-mqtt's RTSP paths. Defaults to the broker address.",
            },
            "rtsp_port": {
                "type": "int",
                "label": "RTSP Port",
                "default": 8554,
                "required": False,
                "description": "Port of ring-mqtt's RTSP server",
            },
            "live_on_motion": {
                "type": "boolean",
                "label": "Go Live On Motion",
                "default": True,
                "required": False,
                "description": "Wake the camera for full-rate video when ring-mqtt reports motion",
            },
            "live_hold_s": {
                "type": "float",
                "label": "Live Hold (s)",
                "default": 15.0,
                "required": False,
                "description": (
                    "Grace period to stay live after a trigger ends before returning to snapshots. "
                    "A motion event is held live for as long as ring-mqtt reports it (its own "
                    "motion_duration, 180s by default); this applies after that. Keep it short — "
                    "reading the stream keeps the camera awake, and an awake Ring camera raises no "
                    "motion events."
                ),
            },
            "min_capture_interval": {
                "label": "Min Capture Interval (s)",
                "type": "float",
                "required": False,
                "default": 0.0,
                "description": (
                    "Minimum seconds between frames returned by this source. "
                    "0 = no source-level limit (the task's own interval applies)."
                ),
            },
            "repair_corruption": {
                "label": "Repair Corrupt Frames",
                "type": "boolean",
                "required": False,
                "default": False,
                "description": REPAIR_CORRUPTION_DESCRIPTION,
            },
            "snapshot_from_live": {
                "label": "Snapshots From Live View",
                "type": "boolean",
                "required": False,
                "default": False,
                "description": (
                    "Fallback for a camera whose ring-mqtt snapshots have stopped: when none has "
                    "arrived for the interval below, briefly open live view and take one frame. "
                    "Has no effect while ring-mqtt snapshots are arriving. Warning: each grab "
                    "wakes the camera, and while it is live the camera raises no motion events, "
                    "so motion during a grab is missed. Going live takes about 2-3s (2.1-2.7s "
                    "measured on a Ring deck camera); Ring drops the stream as soon as the frame "
                    "is taken. Battery cameras also pay for every grab in battery."
                ),
            },
            "live_snapshot_interval_s": {
                "label": "Live Snapshot Interval (s)",
                "type": "float",
                "required": False,
                "default": 120.0,
                "description": (
                    "Seconds without a snapshot before a live-view grab (minimum 30). Each grab "
                    "blinds motion detection for about the 2-3s it takes to go live, so the "
                    "share of time the camera cannot report motion is roughly 3 / interval: "
                    "about 2% at 120s, 10% at 30s. Keep it well above the startup time."
                ),
            },
        }
