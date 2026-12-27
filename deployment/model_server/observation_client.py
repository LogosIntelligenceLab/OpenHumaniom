"""Latest-only observation uploads on an episode-owned second connection."""

import threading
import time
from collections import deque

import numpy as np
from . import protocol
from deployment.recording import action_trace


class ObservationPublisher:
    def __init__(self, connection, generation, timeout, *, image_encoding=None, image_resize=None,
                 image_executor=None, discard_stale_observations=False, observation_upload_hz=None,
                 reuse_fresh_observations=False):
        self.connection, self.generation, self.timeout = connection, generation, timeout
        self.image_encoding, self.image_resize = image_encoding, image_resize
        self.image_executor = image_executor
        self.discard_stale_observations = discard_stale_observations
        self.reuse_fresh_observations = reuse_fresh_observations
        self.upload_period = 0 if observation_upload_hz is None else 1/observation_upload_hz
        self.condition = threading.Condition()
        self.pending = self.ready = self.error = None
        self.sequence = 0
        self.stopped = False
        self.timings = deque(maxlen=32)
        self.phase = "idle"
        self.thread = threading.Thread(target=self._run, name="observation-upload", daemon=True)
        self.thread.start()

    def publish(self, observation, *, rtc_anchor=None):
        captured = time.monotonic()
        raw = dict(observation, state=np.array(observation["state"], np.float32, copy=True),
            images={key: value.copy() for key, value in observation["images"].items()})
        with self.condition:
            if self.error:
                raise RuntimeError("Observation upload failed") from self.error
            if self.pending is not None and self.pending[4] is not None and rtc_anchor is None:
                # Latest-only traffic cannot replace an owned RTC snapshot.
                return
            self.pending = (self.generation, self.sequence, captured, raw, rtc_anchor)
            action_trace.record("observation_publish", generation=self.generation, observation_id=self.sequence,
                                state=raw["state"], captured_monotonic_s=captured, rtc_anchor=rtc_anchor)
            self.sequence += 1
            self.condition.notify()

    def latest(self, last_used, max_age, *, require_anchor=False):
        with self.condition:
            if self.error:
                raise RuntimeError("Observation upload failed") from self.error
            if (self.ready is None or self.ready[1] < last_used
                    or (self.ready[1] == last_used and not self.reuse_fresh_observations)):
                return None
            if require_anchor and len(self.ready) != 4:
                # A background upload is never a replacement for an owned RTC capture.
                return None
            if time.monotonic() - self.ready[2] > max_age:
                if require_anchor:
                    expired = self.ready
                    self.ready = None
                    action_trace.record('observation_discard', reason='expired_owned_rtc',
                        generation=expired[0], observation_id=expired[1],
                        rtc_anchor=expired[3], age_s=time.monotonic()-expired[2])
                    # Returning no work lets the idle worker expire only its own
                    # reservation. The existing action plan still bounds waiting.
                    return None
                if self.discard_stale_observations:
                    # A late upload is never submitted. ContinuousRTC keeps
                    # waiting only while its finite action plan permits it.
                    return None
                raise ValueError("Latest prepared observation is stale")
            return self.ready

    def reset(self, generation):
        with self.condition:
            self.generation = generation
            self.pending = self.ready = None

    @property
    def status(self):
        """Expose bounded timing data without images, task data or credentials."""
        with self.condition:
            return {"phase": self.phase, "generation": self.generation,
                    "ready_id": None if self.ready is None else self.ready[1],
                    "ready_age_s": None if self.ready is None else time.monotonic()-self.ready[2],
                    "error": None if self.error is None else str(self.error),
                    "recent_uploads": list(self.timings)}

    def _run(self):
        next_upload = 0.
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                    if self.stopped:
                        return
                    wait = next_upload-time.monotonic()
                    if wait > 0:
                        self.condition.wait(timeout=wait)
                        continue
                    generation, key, captured, raw, rtc_anchor = self.pending
                    self.pending = None
                    next_upload = time.monotonic()+self.upload_period
                if self.image_resize is not None:
                    from .tools.image_tools import transport_observation
                    raw = transport_observation(raw, self.image_resize)
                began = time.monotonic()
                self.phase = "encoding"
                wire = protocol.pack({"op": "observe", "generation": generation,
                    "observation_id": key, "observation": raw}, image_encoding=self.image_encoding,
                    image_executor=self.image_executor)
                encoded = time.monotonic()
                self.phase = "upload_and_prepare"
                self.connection.send(wire)
                reply = protocol.unpack(self.connection.recv(timeout=self.timeout))
                acknowledged = time.monotonic()
                if not reply.get("ok") or reply["observation_id"] != key or reply["generation"] != generation:
                    raise ValueError("Observation acknowledgment mismatch")
                with self.condition:
                    self.timings.append({"observation_id": key, "generation": generation,
                        "queue_s": began-captured, "encode_s": encoded-began,
                        "upload_prepare_s": acknowledged-encoded,
                        "capture_to_ready_s": acknowledged-captured, "bytes": len(wire),
                        "accepted": bool(reply["accepted"]), "owned_anchor": rtc_anchor is not None})
                    self.phase = "idle"
                    if reply["accepted"] and generation == self.generation:
                        if rtc_anchor is not None:
                            self.ready = (generation, key, captured, rtc_anchor)
                        elif self.ready is None or len(self.ready) == 3:
                            # Update background frames without hiding
                            # the exact acknowledgment awaited by the RTC worker.
                            self.ready = (generation, key, captured)
        except BaseException as error:
            with self.condition:
                if not self.stopped:
                    self.error = error

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        self.connection.close()
        self.thread.join(timeout=self.timeout + 1)
