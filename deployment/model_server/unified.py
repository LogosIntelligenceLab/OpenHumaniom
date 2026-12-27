"""Common native-policy service; persistent numeric diagnostics require opt-in."""

import importlib
import inspect
import logging
import os
import threading
import time

import numpy as np
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosedOK

from . import protocol
from deployment.recording import action_trace
from deployment.runtime.contracts import LAYOUTS, observation, actions, rtc_request, rtc_settings
from deployment.runtime.contracts import PreparedObservationExpired


def _warmup_policy(policy, config, spec, layout, prefix_steps):
    """Warm normal and optional RTC inference, then clear request state."""
    contract = LAYOUTS[layout]
    state = np.zeros(contract["state_dim"], np.float32)
    state[list(contract["quaternion_starts"])] = 1

    def warmup_observation():
        value = {"state": state, "prompt": config["robot"]["warmup_prompt"],
                 "images": {key: np.zeros((480, 640, 3), np.uint8) for key in contract["cameras"]}}
        if hasattr(policy, "warmup_observation"):
            value = policy.warmup_observation(value)
        return value

    try:
        warm_actions = actions(policy.predict(warmup_observation()), spec["horizon"], layout)
    finally:
        policy.reset()
    if prefix_steps:
        obs = warmup_observation()
        # Preserve existing equal-dimension robot warmup inputs. Other layouts
        # use valid physical action rows rather than treating state as actions.
        prefix = (np.tile(state, (prefix_steps, 1)) if contract["state_dim"] == contract["action_dim"]
                  else warm_actions[:prefix_steps].copy())
        context = {"prefix": prefix}
        if "action_times_ns" in obs:
            context["action_times_ns"] = obs["action_times_ns"]
        try:
            actions(policy.predict_rtc(obs, context), spec["horizon"], layout)
        finally:
            policy.reset()


def run_server(config, backend, checkpoint, device, host, port):
    spec = config["models"][backend]
    layout = config["robot"]["layout"]
    contract = LAYOUTS[layout]
    module, name = spec["loader"].split(":")
    started = time.monotonic()
    policy = getattr(importlib.import_module(module), name)(checkpoint, device, spec)
    if getattr(policy, "observation_history", None) is not None or getattr(policy, "ordered_observations", False):
        raise ValueError("Only current-frame policies are supported")
    warmup_in_handler = spec.get("warmup_in_handler", False)
    if type(warmup_in_handler) is not bool:
        raise ValueError("warmup_in_handler must be a boolean")
    support = getattr(policy, "rtc_support", None)
    streaming = bool(spec.get("prepared_observations", False))
    if streaming and not getattr(policy, "prepared_observations", False):
        raise ValueError("This loader cannot prepare observations independently")
    prefix_steps = rtc_settings(config["workflow"], {"rtc_support": support, "horizon": spec["horizon"],
                               "observation_stream": streaming},
                               config["robot"]["execution_steps"])
    _warmup_policy(policy, config, spec, layout, prefix_steps)
    metadata = {"protocol": protocol.VERSION, "backend": backend, "layout": layout,
        "state_dim": contract["state_dim"], "action_dim": contract["action_dim"],
        "horizon": spec["horizon"], "fps": config["robot"]["fps"], "cameras": list(contract["cameras"]),
        "image_color": "RGB", "rtc": bool(prefix_steps), "rtc_support": support, "checkpoint": str(checkpoint),
        "transport_heartbeat": protocol.HEARTBEAT,
        "stateless_requests": getattr(policy, 'stateless_requests', False) is True,
        "ready_seconds": time.monotonic() - started, "server_pid": os.getpid()}
    model_metadata = getattr(policy, 'metadata', None)
    if model_metadata is not None:
        metadata['policy_metadata'] = model_metadata
    image_resize = getattr(policy, "client_image_resize", None)
    if image_resize is not None:
        metadata["client_image_resize"] = list(image_resize)
    execution_constraints = getattr(policy, "execution_constraints", None)
    if execution_constraints is not None:
        metadata["execution_constraints"] = execution_constraints
    physical = getattr(policy, "physical_time_contract", None)
    if physical is not None:
        metadata["physical_time_contract"] = physical
    owner = threading.Lock()
    active_session = []

    def handler(connection):
        path = getattr(getattr(connection, "request", None), "path", "/")
        if path.startswith("/observations/"):
            token = path.removeprefix("/observations/")
            session = active_session[0] if active_session else None
            if session is None or token != session.token:
                connection.close(code=1008, reason="Observation session is not owned by an active client")
                return
            with session.lock:
                if session.closed or session.observer is not None:
                    connection.close(code=1013, reason="One observation producer per session")
                    return
                session.observer = connection
            try:
                connection.send(protocol.pack({"ok": True, "generation": session.generation}))
                for message in connection:
                    request = protocol.unpack(message)
                    if request["op"] != "observe":
                        raise ValueError("Observation channel only accepts observe")
                    accepted = session.prepare(request)
                    connection.send(protocol.pack({"ok": True, "accepted": accepted,
                        "generation": request["generation"], "observation_id": request["observation_id"]}))
            except ConnectionClosedOK:
                return
            except Exception:
                logging.exception("Observation preparation failed")
                connection.close(code=1011, reason="Observation preparation failed")
            finally:
                with session.lock:
                    session.observer = None
            return
        if not owner.acquire(blocking=False):
            connection.close(code=1013, reason="One robot client at a time")
            return
        try:
            policy.reset()
            if warmup_in_handler:
                _warmup_policy(policy, config, spec, layout, prefix_steps)
            session = None
            greeting = dict(metadata)
            if streaming:
                from .observations import PreparedSession
                session = PreparedSession(policy, layout)
                active_session[:] = [session]
                greeting["observation_stream"] = {"protocol": protocol.OBSERVATION_STREAM,
                    "token": session.token, "generation": 0, "slots": 4}
            connection.send(protocol.pack({"metadata": greeting}))
            for message in connection:
                try:
                    request = protocol.unpack(message)
                    if request['op'] == 'ping':
                        if type(request.get('id')) is not int:
                            raise ValueError('Expected an integer heartbeat id')
                        connection.send(protocol.pack({'ok': True, 'op': 'pong', 'id': request['id']}))
                        continue
                    if request["op"] == "reset":
                        policy.reset()
                        generation = session.reset() if session is not None else None
                        connection.send(protocol.pack({"ok": True, "generation": generation}))
                        continue
                    if request["op"] not in {"infer", "infer_prepared"}:
                        raise ValueError("Unknown operation")
                    diagnostic = getattr(policy, "set_diagnostic_sink", None)
                    if action_trace.detailed() and diagnostic is not None:
                        def sink(event, **fields):
                            action_trace.record(event, request_id=request["id"],
                                generation=request.get("generation"), observation_id=request.get("observation_id"), **fields)
                        diagnostic(sink)
                    prediction_started = time.monotonic()
                    prediction_cpu_started = time.thread_time()
                    if request["op"] == "infer_prepared":
                        if session is None or "rtc" not in request:
                            raise ValueError("Prepared inference requires an RTC observation stream")
                        prepared = session.get(request["generation"], request["observation_id"],
                            config["workflow"].get("rtc_max_observation_age_s", .15))
                        rtc = rtc_request(request["rtc"], spec["horizon"], support, layout)
                        result = policy.predict_prepared_rtc(prepared, rtc)
                    else:
                        obs = observation(request["observation"], layout)
                        if "rtc" in request:
                            rtc = rtc_request(request["rtc"], spec["horizon"], support, layout)
                            result = policy.predict_rtc(obs, rtc)
                        else:
                            result = policy.predict(obs)
                    result = actions(result, spec["horizon"], layout)
                    prediction_seconds = time.monotonic() - prediction_started
                    if action_trace.enabled():
                        action_trace.record("policy_output", request_id=request["id"],
                            generation=request.get("generation"), observation_id=request.get("observation_id"),
                            action_shape=list(result.shape),
                            prediction_seconds=prediction_seconds)
                    connection.send(protocol.pack({"ok": True, "id": request["id"], "layout": layout,
                        "actions": result, "timing": {"server_prediction_s": prediction_seconds,
                            "server_thread_cpu_s": time.thread_time() - prediction_cpu_started,
                            "server_load_average": list(os.getloadavg())}}))
                except ConnectionClosedOK:
                    break
                except PreparedObservationExpired as error:
                    connection.send(protocol.pack({"ok": False, "id": request["id"],
                        "error": str(error), "code": "prepared_observation_expired"}))
                except Exception as error:
                    action_trace.record("inference_error", error=repr(error))
                    logging.exception("Inference failed")
                    connection.send(protocol.pack({"ok": False, "error": str(error)}))
                    connection.close(code=1011, reason="Inference failed")
                    break
                finally:
                    diagnostic = getattr(policy, "set_diagnostic_sink", None)
                    if diagnostic is not None:
                        diagnostic(None)
        finally:
            try:
                if active_session:
                    active_session.pop().close()
                policy.reset()
            finally:
                owner.release()

    options = {"compression": None, "max_size": protocol.MAX_MESSAGE}
    if "ping_interval" in inspect.signature(serve).parameters:
        options["ping_interval"] = None
    with serve(handler, host, port, **options) as server:
        print(f"READY ws://{host}:{port} backend={backend} checkpoint={checkpoint}", flush=True)
        server.serve_forever()
