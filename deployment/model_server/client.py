"""A model-neutral connection; one serialized request stream per client."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import datetime
import json
import os
from pathlib import Path
import inspect
import logging
import threading
import time

from websockets.sync.client import connect
from websockets.protocol import State

from . import protocol
from deployment.runtime.endpoints import websocket_url
from deployment.recording import action_trace
from deployment.runtime.contracts import (
    LAYOUTS, PreparedObservationExpiredBeforeSend, PreparedObservationExpired, actions, observation, rtc_request,
)


class RemotePolicy:
    HEARTBEAT_INTERVAL_S = 10

    def __init__(self, host, port, backend, robot, timeout=30):
        self.host, self.port, self.backend = host, port, backend
        self.robot, self.timeout = robot, timeout
        self.future = None
        self.sequence = 0
        self.heartbeat_stop = threading.Event()
        self.heartbeat_thread = None
        self.heartbeat_count = 0
        self.last_heartbeat_at = None
        self.transport_error = None
        self.connected_at = None
        self.request_scoped = self.failed = self.closed = False
        self.image_pool = None
        self.publisher = None
        self.rtc_timings = deque(maxlen=32)

    def report_rtc_delay(self, elapsed, limit, *, reason="late_response", plan=None):
        """Save only timing/identity on anomalies when the task enables it."""
        directory = self.robot.get("rtc_diagnostics_directory")
        if not directory:
            return
        try:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            target = path / f"rtc_delay_{os.getpid()}.json"
            draft = target.with_suffix(".tmp")
            value = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     "pid": os.getpid(), "checkpoint": self.metadata.get("checkpoint"),
                     "backend": self.backend, "layout": self.robot["layout"],
                     "response_s": elapsed, "limit_s": limit, "load_average": os.getloadavg(),
                     "reason": reason, "plan": plan,
                     "observations": self.publisher.status if self.publisher is not None else None,
                     "recent_requests": list(self.rtc_timings)}
            draft.write_text(json.dumps(value, indent=2) + "\n")
            draft.replace(target)
            print(f"RTC_DELAY_DIAGNOSTIC: {target.resolve()}", flush=True)
        except Exception:
            logging.exception("Could not save RTC timing diagnostic")

    def _connection_options(self):
        options = dict(compression=None, max_size=protocol.MAX_MESSAGE, open_timeout=10)
        if "proxy" in inspect.signature(connect).parameters:
            options["proxy"] = None
        if "ping_interval" in inspect.signature(connect).parameters:
            options["ping_interval"] = 10
        if "ping_timeout" in inspect.signature(connect).parameters:
            options["ping_timeout"] = None
        return options

    def _open_transport(self):
        connection = connect(websocket_url(self.host, self.port), **self._connection_options())
        try:
            metadata = protocol.unpack(connection.recv(timeout=30))["metadata"]
            action_trace.record("policy_connected", metadata={key: value for key, value in metadata.items()
                if key != "observation_stream"})
            layout = self.robot["layout"]
            if (metadata["protocol"] != protocol.VERSION or metadata["backend"] != self.backend
                    or metadata["layout"] != layout or metadata["fps"] != self.robot["fps"]
                    or metadata["cameras"] != list(LAYOUTS[layout]["cameras"])):
                raise ValueError("Server/robot contract mismatch")
            if bool(metadata.get("physical_time_contract")) != bool(self.robot.get("physical_time", False)):
                raise ValueError("Server/robot physical-time contract mismatch")
            constraints = metadata.get("execution_constraints")
            if constraints is not None:
                if (not isinstance(constraints, dict) or set(constraints) != {"execution_steps"}
                        or type(constraints["execution_steps"]) is not int
                        or constraints["execution_steps"] != self.robot["execution_steps"]):
                    raise ValueError("Server/robot action-selection execution constraint mismatch")
            if metadata.get("observation_history_mode") is not None or metadata.get("observation_history") is not None:
                raise ValueError("Server requests unsupported observation history")
            resize = self.robot.get("image_resize")
            if resize is not None and metadata.get("client_image_resize") != list(resize):
                raise ValueError("Server does not support the requested native client image resize")
            return connection, metadata
        except BaseException:
            connection.close()
            raise

    def __enter__(self):
        self.connection, self.metadata = self._open_transport()
        self.connected_at = time.monotonic()
        self.request_scoped = self.metadata.get('stateless_requests') is True
        if self.request_scoped and (self.metadata.get('rtc') or self.metadata.get('rtc_support')
                                    or self.metadata.get('observation_stream')):
            self.connection.close()
            raise ValueError('Request-scoped transport cannot carry stateful RTC or observation streams')
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-request")
        workers = self.robot.get("image_workers", 1)
        if workers > 1:
            self.image_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rgb-encoding")
        self.publisher = None
        self.last_observation = -1
        stream = self.metadata.get("observation_stream")
        if stream:
            from .observation_client import ObservationPublisher
            secondary = None
            try:
                if stream["protocol"] != protocol.OBSERVATION_STREAM:
                    raise ValueError("Unsupported observation streaming protocol")
                observation_port = self.port+self.robot.get("observation_port_offset", 0)
                if not 0 < observation_port <= 65535:
                    raise ValueError("Observation port is outside the TCP port range")
                secondary = connect(websocket_url(self.host, observation_port, f"observations/{stream['token']}"),
                                    **self._connection_options())
                reply = protocol.unpack(secondary.recv(timeout=self.timeout))
                if not reply.get("ok"):
                    raise ValueError("Observation stream attachment failed")
                image_options = {key: self.robot[key] for key in
                                 ("image_encoding", "image_resize", "discard_stale_observations",
                                  "observation_upload_hz", "reuse_fresh_observations")
                           if self.robot.get(key) is not None}
                if self.image_pool is not None:
                    image_options["image_executor"] = self.image_pool
                self.publisher = ObservationPublisher(secondary, reply["generation"], self.timeout, **image_options)
            except BaseException:
                if secondary is not None:
                    secondary.close()
                self.connection.close()
                self.pool.shutdown()
                if self.image_pool is not None:
                    self.image_pool.shutdown()
                raise
        if self.request_scoped:
            self.connection.close()
        elif self.metadata.get('transport_heartbeat') == protocol.HEARTBEAT:
            self.heartbeat_thread = threading.Thread(target=self._keepalive, daemon=True, name='policy-heartbeat')
            self.heartbeat_thread.start()
        return self

    @property
    def connected(self):
        if self.request_scoped:
            return not self.closed and not self.failed
        connection = getattr(self, 'connection', None)
        return connection is not None and connection.state is State.OPEN

    @property
    def transport_status(self):
        connection = getattr(self, 'connection', None)
        return {'mode': 'per_request' if self.request_scoped else 'persistent',
                'state': ('ready' if self.connected else 'failed') if self.request_scoped else
                         connection.state.name.lower() if connection is not None else 'disconnected',
                'application_heartbeat': self.metadata.get('transport_heartbeat'),
                'heartbeat_count': self.heartbeat_count,
                'heartbeat_age_s': None if self.last_heartbeat_at is None else time.monotonic() - self.last_heartbeat_at,
                'connection_age_s': None if self.connected_at is None else time.monotonic() - self.connected_at,
                'close_code': getattr(connection, 'close_code', None),
                'close_reason': getattr(connection, 'close_reason', None), 'error': self.transport_error}

    def __exit__(self, *error):
        self.closed = True
        self.heartbeat_stop.set()
        try:
            self.connection.close()
        finally:
            if self.heartbeat_thread is not None:
                self.heartbeat_thread.join(timeout=2)
            try:
                if self.publisher is not None:
                    self.publisher.close()
            finally:
                try:
                    self.pool.shutdown(wait=True, cancel_futures=True)
                finally:
                    if self.image_pool is not None:
                        self.image_pool.shutdown(wait=True, cancel_futures=True)

    def _keepalive(self):
        while not self.heartbeat_stop.wait(self.HEARTBEAT_INTERVAL_S):
            if not self.connected:
                return
            if self.future is not None and not self.future.done():
                continue
            try:
                self.pool.submit(self._ping).result()
            except Exception as error:
                self.transport_error = f'{type(error).__name__}: {error}'
                logging.warning('Policy application heartbeat failed: %s', self.transport_error)
                self.connection.close()
                return

    def _ping(self):
        sequence = self.sequence
        self.sequence += 1
        self.connection.send(protocol.pack({'op': 'ping', 'id': sequence}))
        reply = protocol.unpack(self.connection.recv(timeout=min(10, self.timeout)))
        if reply.get('ok') is not True or reply.get('op') != 'pong' or reply.get('id') != sequence:
            raise ValueError('Model heartbeat response mismatch')
        self.heartbeat_count += 1
        self.last_heartbeat_at = time.monotonic()

    def _infer(self, obs, rtc=None):
        layout = self.robot["layout"]
        observation(obs, layout)
        sequence = self.sequence
        self.sequence += 1
        action_trace.record("inference_request", request_id=sequence, state=obs["state"],
                            prefix=None if rtc is None else rtc["prefix"])
        start = time.monotonic()
        request = {"op": "infer", "id": sequence, "observation": obs}
        if self.robot.get("image_resize") is not None:
            from .tools.image_tools import transport_observation
            request["observation"] = transport_observation(obs, self.robot["image_resize"])
        if rtc is not None:
            request["rtc"] = rtc_request(rtc, self.metadata["horizon"],
                                         self.metadata.get("rtc_support"), layout)
        try:
            if self.request_scoped:
                connection, metadata = self._open_transport()
                for key in ('protocol', 'backend', 'checkpoint', 'layout', 'fps', 'horizon', 'state_dim',
                            'action_dim', 'cameras', 'policy_metadata', 'stateless_requests'):
                    if metadata.get(key) != self.metadata.get(key):
                        connection.close()
                        raise ValueError('Model identity changed before request: ' + key)
                self.connection = connection
                self.connected_at = time.monotonic()
            self.connection.send(protocol.pack(request, image_encoding=self.robot.get("image_encoding"),
                                               image_executor=self.image_pool))
            value = protocol.unpack(self.connection.recv(timeout=self.timeout))
            if not value.get("ok"):
                raise RuntimeError(value.get("error", "Model inference failed"))
            if value["id"] != sequence or value["layout"] != layout:
                raise ValueError("Inference response ID/layout mismatch")
            result = actions(value["actions"], self.metadata["horizon"], layout)
            action_trace.record("model_result", request_id=sequence, actions=result,
                                response_seconds=time.monotonic()-start)
            return result, time.monotonic() - start
        except BaseException as error:
            self.failed = True
            self.transport_error = f'{type(error).__name__}: {error}'
            self.connection.close()
            raise
        finally:
            if self.request_scoped:
                self.connection.close()

    def submit(self, obs, rtc=None):
        if not self.connected:
            raise ConnectionError('Model connection is closed; reconnect before inference')
        if self.future is not None and not self.future.done():
            raise RuntimeError("Only one inference may be outstanding")
        # Copy the committed prefix before another thread consumes the queue.
        if rtc is not None:
            rtc = rtc_request(rtc, self.metadata["horizon"],
                              self.metadata.get("rtc_support"), self.robot["layout"])
        self.future = self.pool.submit(self._infer, obs, rtc)
        return self.future

    def reset(self, *, timeout=None):
        # Drain an old response before resetting; it can never become a new
        # episode's action. No robot movement occurs while draining.
        if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout < float("inf")):
            raise ValueError("Reset timeout must be finite and positive")
        deadline = None if timeout is None else time.monotonic() + timeout
        def remaining(default):
            if deadline is None:
                return default
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError("Policy reset timed out")
            return min(default, budget)
        if self.future is not None:
            try:
                self.future.result(timeout=remaining(self.timeout + 1))
            except PreparedObservationExpired:
                pass
            self.future = None
        self.pool.submit(self._reset_policy, deadline).result()

    def _reset_policy(self, deadline=None):
        if self.request_scoped:
            return
        timeout = self.timeout if deadline is None else min(self.timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("Policy reset timed out")
        self.connection.send(protocol.pack({"op": "reset"}))
        response = protocol.unpack(self.connection.recv(timeout=timeout))
        if not response.get("ok"):
            raise RuntimeError("Policy reset failed")
        if getattr(self, "publisher", None) is not None:
            self.publisher.reset(response["generation"])
            self.last_observation = -1
        action_trace.record("policy_reset", generation=response.get("generation"))

    def publish_observation(self, obs, *, rtc_anchor=None):
        if self.publisher is None:
            raise ValueError("Continuous RTC requires an observation-stream server")
        observation(obs, self.robot["layout"])
        self.publisher.publish(obs, rtc_anchor=rtc_anchor)

    def submit_latest(self, prefix, max_age, *, action_times_ns=None, reserve_prefix=None):
        if self.future is not None and not self.future.done():
            raise RuntimeError("Only one inference may be outstanding")
        ready = (self.publisher.latest(self.last_observation, max_age, require_anchor=True)
                 if reserve_prefix is not None else self.publisher.latest(self.last_observation, max_age))
        if ready is None:
            return None
        if reserve_prefix is not None:
            if action_times_ns is not None:
                raise ValueError("Physical-time schedules cannot use discrete observation anchors")
            prefix = reserve_prefix(ready[3] if len(ready) > 3 else None)
            if prefix is None:
                self.last_observation = ready[1]
                return None
            action_trace.record("rtc_origin_binding", generation=ready[0], observation_id=ready[1],
                                observation_anchor=ready[3], prefix_steps=len(prefix))
        value = {"prefix": prefix}
        if action_times_ns is not None:
            value["action_times_ns"] = action_times_ns
        context = rtc_request(value, self.metadata["horizon"],
                              self.metadata["rtc_support"], self.robot["layout"])
        self.last_observation = ready[1]
        self.prepared_submitted_at = time.monotonic()
        self.future = self.pool.submit(self._infer_prepared, ready, context, max_age)
        if action_trace.enabled():
            self.future.trace_observation = {"generation": ready[0], "observation_id": ready[1]}
        return self.future

    def _infer_prepared(self, ready, rtc, max_age):
        generation, key, captured = ready[:3]
        start = time.monotonic()
        if start - captured > max_age:
            raise PreparedObservationExpiredBeforeSend("Prepared observation expired before inference")
        sequence = self.sequence
        self.sequence += 1
        action_trace.record("inference_request", request_id=sequence, generation=generation,
                            observation_id=key, captured_monotonic_s=captured, prefix=rtc["prefix"])
        self.connection.send(protocol.pack({"op": "infer_prepared", "id": sequence,
            "generation": generation, "observation_id": key, "rtc": rtc}))
        sent = time.monotonic()
        wire = self.connection.recv(timeout=self.timeout)
        received = time.monotonic()
        value = protocol.unpack(wire)
        if not value.get("ok"):
            if (value.get("code") == "prepared_observation_expired" and value.get("id") == sequence
                    and (self.robot.get("discard_stale_observations", False)
                         or (len(ready) == 4 and ready[3] is not None))):
                raise PreparedObservationExpired(value["error"])
            raise RuntimeError(value.get("error", "Prepared inference failed"))
        if value["id"] != sequence or value["layout"] != self.robot["layout"]:
            raise ValueError("Prepared inference response ID/layout mismatch")
        result = actions(value["actions"], self.metadata["horizon"], self.robot["layout"])
        if action_trace.enabled():
            action_trace.record("model_result", request_id=sequence, generation=generation, observation_id=key,
                                actions=result,
                                response_seconds=time.monotonic()-start)
        elapsed = time.monotonic() - start
        if self.robot.get("rtc_diagnostics_directory"):
            self.rtc_timings.append({"request_id": sequence, "generation": generation,
                "observation_id": key, "client_queue_s": start - getattr(self, "prepared_submitted_at", start),
                "send_s": sent-start, "reply_wait_s": received-sent,
                "decode_s": time.monotonic()-received, "response_s": elapsed,
                "observation_age_at_send_s": start-captured, "server": value.get("timing")})
        return result, elapsed
