"""Bounded, episode-owned CPU observation preparation for streaming policies."""

from collections import OrderedDict
import secrets
import threading
import time

from deployment.runtime.contracts import observation, PreparedObservationExpired
from deployment.recording import action_trace


class PreparedSession:
    def __init__(self, policy, layout):
        self.policy, self.layout = policy, layout
        self.token = secrets.token_hex(24)
        self.lock = threading.Lock()
        self.generation = 0
        self.slots = OrderedDict()
        self.closed = False
        self.observer = None

    def prepare(self, request):
        generation, key = request["generation"], request["observation_id"]
        if type(generation) is not int or type(key) is not int or key < 0:
            raise ValueError("Invalid observation generation/id")
        raw = observation(request["observation"], self.layout)
        action_trace.record("observation_received", generation=generation, observation_id=key,
                            state=raw["state"])
        with self.lock:
            if self.closed or generation != self.generation:
                return False
        prepared = self.policy.prepare(raw)
        with self.lock:
            if self.closed or generation != self.generation:
                return False
            if self.slots and key <= next(reversed(self.slots)):
                raise ValueError("Observation IDs must increase")
            self.slots[key] = (prepared, time.monotonic())
            while len(self.slots) > 4:
                self.slots.popitem(last=False)
        return True

    def get(self, generation, key, max_age):
        with self.lock:
            if self.closed or generation != self.generation:
                raise ValueError("Prepared observation expired or belongs to another episode")
            if key not in self.slots:
                raise PreparedObservationExpired("Prepared observation was evicted before evaluation")
            prepared, received = self.slots[key]
            if time.monotonic() - received > max_age:
                raise PreparedObservationExpired("Prepared observation is stale")
            return prepared

    def reset(self):
        with self.lock:
            self.generation += 1
            self.slots.clear()
            return self.generation

    def close(self):
        with self.lock:
            self.closed = True
            self.slots.clear()
            observer = self.observer
        if observer is not None:
            observer.close()
