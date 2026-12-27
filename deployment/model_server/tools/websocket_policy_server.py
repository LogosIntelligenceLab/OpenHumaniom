# Copyright 2025 Jinhui YE / HKUST University.
# Licensed under the MIT License.
# See THIRD_PARTY_NOTICES.md for the full license.

from __future__ import annotations

import asyncio
import logging
import time

import cv2
import numpy as np
import websockets.asyncio.server
import websockets.frames

from . import msgpack_numpy


class Timing:
    def __init__(self, name: str) -> None:
        self.name = name
        self.start_time = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000
        logging.debug("%s took %.2f ms", self.name, elapsed_ms)
        return False


class WebsocketPolicyServer:
    """Serve policy requests over WebSocket."""

    def __init__(
        self,
        policy,
        host: str = "0.0.0.0",
        port: int = 10093,
        idle_timeout: int = -1,  # unit: seconds; -1 means never close
        metadata: dict | None = None,
        send_initial_metadata: bool = True,
        image_decode_mode: str = "rgb",
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._send_initial_metadata = bool(send_initial_metadata)
        if image_decode_mode != "rgb":
            raise ValueError("image_decode_mode must be 'rgb'")
        self._idle_timeout = idle_timeout
        self._last_active = time.time()
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            if self._idle_timeout > 0:
                await self._idle_watchdog(server)
            else:
                await server.serve_forever()

    async def _idle_watchdog(self, server):
        while True:
            await asyncio.sleep(5)
            if time.time() - self._last_active > self._idle_timeout:
                logging.info("Idle timeout (%ss) reached, shutting down server.", self._idle_timeout)
                server.close()
                await server.wait_closed()
                break

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection):
        logging.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()

        if self._send_initial_metadata:
            await websocket.send(packer.pack({"metadata": self._metadata}))

        while True:
            try:
                msg = msgpack_numpy.unpackb(await websocket.recv())
                msg = self._normalize_protocol_keys(msg)
                self._last_active = time.time()
                ret = self._route_message(msg)
                await websocket.send(packer.pack(ret))
            except websockets.ConnectionClosed:
                logging.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                logging.exception("WebSocket request failed")
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error.",
                )
                raise

    @staticmethod
    def decode_image(buf):
        if not isinstance(buf, (bytes, bytearray, memoryview)):
            return buf
        image = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid encoded camera image")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _as_text_key(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    @classmethod
    def _normalize_protocol_keys(cls, value):
        if isinstance(value, dict):
            return {
                cls._as_text_key(k) if isinstance(k, bytes) else k: cls._normalize_protocol_keys(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [cls._normalize_protocol_keys(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cls._normalize_protocol_keys(v) for v in value)
        return value

    def _run_policy_infer(self, payload: dict) -> dict:
        unsupported = {"batch_images", "batch_image_keys", "view_mask", "instructions", "stat_key", "reset"}
        invalid = unsupported.intersection(payload)
        if invalid:
            raise ValueError(f"Unsupported inference fields: {sorted(invalid)}")
        camera_fields = {"image", "images"}.intersection(payload)
        if len(camera_fields) != 1:
            raise ValueError("Expected one named camera mapping")
        field = camera_fields.pop()
        cameras = payload[field]
        if not isinstance(cameras, dict):
            raise ValueError(f"{field} must be a camera mapping")
        observation = dict(payload)
        observation[field] = {key: self.decode_image(value) for key, value in cameras.items()}
        result = self._policy.infer(observation)
        if isinstance(result, np.ndarray):
            return {"actions": result}
        if not isinstance(result, dict):
            raise TypeError("Expected a policy result mapping or action array")
        return result

    def _route_message(self, msg) -> dict:
        message = msg if isinstance(msg, dict) else {}
        req_id = message.get("request_id", "default")
        mtype = message.get("type")
        payload = message.get("payload", {} if mtype == "reset" else None)

        if mtype == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}

        if mtype == "metadata":
            return {
                "status": "ok",
                "ok": True,
                "type": "metadata",
                "request_id": req_id,
                "metadata": self._metadata,
            }

        if not isinstance(payload, dict):
            return {
                "status": "error",
                "ok": False,
                "type": "unknown",
                "request_id": req_id,
                "error": {"message": "Payload must be a dict", "payload_type": str(type(payload))},
            }

        if mtype == "reset":
            try:
                self._policy.reset()
            except Exception as e:
                logging.exception("Policy reset error (request_id=%s)", req_id)
                return {
                    "status": "error",
                    "ok": False,
                    "type": "reset",
                    "request_id": req_id,
                    "error": {"message": str(e)},
                }
            return {
                "status": "ok",
                "ok": True,
                "type": "reset",
                "request_id": req_id,
            }

        if mtype == "infer":
            try:
                with Timing("all"):
                    output_dict = self._run_policy_infer(payload)
            except Exception as e:
                logging.exception("Policy inference error (request_id=%s)", req_id)
                return {
                    "status": "error",
                    "ok": False,
                    "type": "inference_result",
                    "request_id": req_id,
                    "error": {"message": str(e)},
                }
            return {
                "status": "ok",
                "ok": True,
                "type": "inference_result",
                "request_id": req_id,
                "data": output_dict,
            }

        return {
            "status": "error",
            "ok": False,
            "type": "unknown",
            "request_id": req_id,
            "error": {"message": f"Unsupported message type '{mtype}'"},
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    raise NotImplementedError("This module is not intended to be run directly.")
