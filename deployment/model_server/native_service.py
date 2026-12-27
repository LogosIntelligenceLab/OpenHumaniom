"""Single-owner native policy service using the existing bounded NumPy protocol.

The caller owns observation/action semantics. This service owns only connections,
request ordering and reset. It has no robot, model or training imports.
"""

import threading
import time
import json
import traceback
from collections import deque

from . import protocol


def serve_native(policy, metadata, host, port, ready=None, stop_event=None):
    """Expose policy.predict(observation, rtc) and policy.reset() over WebSocket."""
    from websockets.sync.server import serve
    from websockets.exceptions import ConnectionClosed
    owner = threading.Lock()
    source_decode = None
    if metadata.get('source_camera_jpeg_v1') is True:
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial
        from deployment.robots.unitree_g1.jpeg_observation import decode_request
        image_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='g1-source-jpeg')
        source_decode = partial(decode_request, geometry=policy.image_geometry,
            keep_sensor_pair=getattr(policy, 'stereo_geometry', None) is not None,
            image_executor=image_executor)

    def handler(connection):
        if not owner.acquire(blocking=False):
            connection.close(code=1013, reason="One client at a time")
            return
        try:
            policy.reset()
            connection.send(protocol.pack({"metadata": metadata}))
            sequence = -1
            for message in connection:
                decode_started = time.perf_counter()
                request = protocol.unpack(message)
                decode_s = time.perf_counter() - decode_started
                try:
                    identifier = request["id"]
                    operation = request["op"]
                    if operation not in ("infer", "reset") or type(identifier) is not int or identifier <= sequence:
                        raise ValueError("Expected a strictly increasing request id")
                    sequence = identifier
                    if operation == "reset":
                        policy.reset()
                        connection.send(protocol.pack({"ok": True, "op": operation, "id": identifier}))
                        continue
                    observation = request["observation"]
                    if 'source_camera_jpeg_v1' in observation:
                        if source_decode is None:
                            raise ValueError('Source camera JPEG was not negotiated')
                        started = time.perf_counter()
                        observation = source_decode(observation)
                        decode_s += time.perf_counter()-started
                    predict_started = time.perf_counter()
                    output = policy.predict(observation, request.get("rtc"))
                    predict_s = time.perf_counter() - predict_started
                    connection.send(protocol.pack({"ok": True, "op": operation, "id": identifier,
                        "anchor_s": request["observation"]["anchor_s"], "actions": output,
                        "server_timing": {'request_unpack_s': decode_s, 'policy_predict_s': predict_s}}))
                except ConnectionClosed:
                    # Normal after the client invalidates a timed-out request.
                    break
                except Exception as error:
                    detail = traceback.format_exc(limit=12)[-6000:]
                    print('NATIVE_SERVER_ERROR ' + detail, flush=True)
                    connection.send(protocol.pack({"ok": False, "error": str(error), 'error_detail': detail}))
                    connection.close(code=1011, reason="Native inference rejected")
                    break
        finally:
            try:
                policy.reset()
            finally:
                owner.release()

    with serve(handler, host, port, compression="deflate", max_size=protocol.MAX_MESSAGE,
               ping_interval=None) as server:
        if ready is not None:
            ready(server)
        if stop_event is not None:
            def stop_when_requested():
                stop_event.wait()
                server.shutdown()
            threading.Thread(target=stop_when_requested, daemon=True).start()
        print(f"NATIVE_READY ws://{host}:{port} motion=false", flush=True)
        server.serve_forever()


class NativeClient:
    """One connection, one in-flight async request. No robot or layout interpretation."""

    def __init__(self, host, port, timeout=30, compression=None, prepare_observation=None,
                 compress_settings=None, image_encoding=None, image_executor=None):
        from concurrent.futures import ThreadPoolExecutor
        from websockets.sync.client import connect
        self.timeout = timeout
        self.prepare_observation = prepare_observation
        if image_encoding not in protocol.IMAGE_ENCODINGS:
            raise ValueError('Unsupported lossless image encoding')
        self.image_encoding = image_encoding
        self.image_executor = image_executor
        self.inference_timeout = timeout
        self.lock = threading.Lock()
        self.failed = self.closed = False
        options = {}
        if compress_settings is not None:
            if compression != 'deflate':
                raise ValueError('Explicit compression settings require deflate')
            from websockets.extensions.permessage_deflate import ClientPerMessageDeflateFactory
            options['extensions'] = [ClientPerMessageDeflateFactory(compress_settings=compress_settings)]
        from deployment.runtime.endpoints import websocket_url
        self.connection = connect(websocket_url(host, port), compression=compression, open_timeout=timeout,
                                  max_size=protocol.MAX_MESSAGE, ping_interval=None, **options)
        try:
            self.metadata = protocol.unpack(self.connection.recv(timeout=timeout))["metadata"]
        except BaseException:
            self.connection.close()
            raise
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.identifier = 0
        self.capture_latencies = deque(maxlen=128)
        self.last_timing_log = time.monotonic()
        self.timing_samples = deque(maxlen=128)

    def submit(self, observation, rtc=None):
        with self.lock:
            self._require_available()
            self.identifier += 1
            identifier = self.identifier
            if self.prepare_observation is None:
                payload = protocol.pack({"op": "infer", "id": identifier,
                                         "observation": observation, "rtc": rtc}, image_encoding=self.image_encoding)
                self.future = self.pool.submit(self._request, payload, "infer", identifier)
            else:
                self.future = self.pool.submit(self._prepared_request, observation, rtc, identifier, time.perf_counter())
            return self.future

    def _prepared_request(self, observation, rtc, identifier, submitted=None):
        """Prepare on the sending host's request worker, never its control tick."""
        started = time.perf_counter()
        phase = 'prepare_observation'
        try:
            prepared = self.prepare_observation(observation)
            prepared_at = time.perf_counter()
            phase = 'pack_observation_and_prefix'
            payload = protocol.pack({'op':'infer','id':identifier,'observation':prepared,'rtc':rtc},
                image_encoding=self.image_encoding,image_executor=self.image_executor)
            packed_at = time.perf_counter()
        except Exception as error:
            print('NATIVE_REQUEST_ERROR '+json.dumps(dict(request_id=identifier,phase=phase,
                error_type=type(error).__name__,error=str(error))),flush=True)
            raise
        response = self._request(payload, 'infer', identifier)
        timing = response.setdefault('client_timing', {})
        timing.update(request_queue_s=started-(submitted or started),prepare_s=prepared_at-started,
            pack_s=packed_at-prepared_at,submit_to_action_s=time.perf_counter()-(submitted or started),
            payload_bytes=len(payload),prefix_steps=len(rtc['prefix']) if rtc is not None and 'prefix' in rtc else 0)
        capture = observation.get('image_capture_s')
        if isinstance(capture, (int, float)) and capture > 0:
            elapsed = time.time() - capture
            self.capture_latencies.append(elapsed)
            timing['capture_to_action_s'] = elapsed
        self.timing_samples.append(dict(timing))
        if time.monotonic() - self.last_timing_log >= 30:
            self._timing_summary()
        return response

    def _timing_summary(self):
        if self.capture_latencies:
            import numpy as np
            values = np.asarray(self.capture_latencies)
            print('NATIVE_IMAGE_TO_ACTION ' + json.dumps(dict(samples=len(values),
                p50_s=float(np.percentile(values, 50)),p95_s=float(np.percentile(values, 95)),
                max_s=float(values.max()),scope='source_camera_timestamp_to_client_action_receive')),flush=True)
            self.last_timing_log = time.monotonic()
        if self.timing_samples:
            import numpy as np
            fields = ['request_queue_s','prepare_s','pack_s','send_s','wait_reply_s','reply_unpack_s',
                'server_predict_s','submit_to_action_s','capture_to_action_s']
            summary = {}
            for key in fields:
                values = [r[key] for r in self.timing_samples if key in r]
                if values:summary[key] = dict(p50_s=float(np.percentile(values,50)),p95_s=float(np.percentile(values,95)),max_s=max(values))
            print('NATIVE_REQUEST_TIMING ' + json.dumps(dict(samples=len(self.timing_samples),
                stages=summary,last_request=self.timing_samples[-1])),flush=True)
            self.last_timing_log = time.monotonic()

    def _require_available(self):
        if self.closed or self.failed:
            raise RuntimeError("Policy connection is unusable; create a new client after stopping playback")
        if self.future is not None and not self.future.done():
            raise RuntimeError("Drain in-flight inference before another request or reset")

    def _request(self, payload, operation, identifier):
        began = time.perf_counter()
        phase = 'send'
        try:
            self.connection.send(payload)
            sent = time.perf_counter()
            timeout = self.inference_timeout if operation == "infer" else self.timeout
            phase = 'wait_reply'
            raw = self.connection.recv(timeout=timeout)
            received = time.perf_counter()
            phase = 'unpack_reply'
            response = protocol.unpack(raw)
            if response.get("ok") is not True:
                raise RuntimeError(response.get("error", "Policy request rejected")+'\n'+response.get('error_detail',''))
            if response.get("op") != operation or response.get("id") != identifier:
                raise ValueError("Policy response operation/identity mismatch")
            if operation == 'infer':
                response['client_received_monotonic_s'] = time.monotonic()
                response['client_timing'] = dict(request_id=identifier,send_s=sent-began,
                    wait_reply_s=received-sent,reply_unpack_s=time.perf_counter()-received,
                    server_predict_s=response.get('server_timing',{}).get('policy_predict_s',0.))
                response['client_timing']['server_request_unpack_s'] = response.get('server_timing',{}).get('request_unpack_s',0.)
            return response
        except BaseException as error:
            print('NATIVE_REQUEST_ERROR ' + json.dumps(dict(request_id=identifier,operation=operation,
                phase=phase,elapsed_s=time.perf_counter()-began,error_type=type(error).__name__,error=str(error)[-7000:])),flush=True)
            # A timeout leaves the request outcome unknown. Never consume a late
            # infer reply as a reset acknowledgement or resume this connection.
            with self.lock:
                self.failed = True
            self.connection.close()
            raise

    def reset(self):
        with self.lock:
            self._require_available()
            self.identifier += 1
            identifier = self.identifier
            payload = protocol.pack({"op": "reset", "id": identifier})
            self.future = self.pool.submit(self._request, payload, "reset", identifier)
            future = self.future
        future.result()

    def close(self):
        with self.lock:
            self.closed = True
        self.connection.close()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self._timing_summary()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()
