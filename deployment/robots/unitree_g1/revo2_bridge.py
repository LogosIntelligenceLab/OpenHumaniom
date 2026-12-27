"""Revo2 worker that isolates rclpy from the controller environment."""

import os
import subprocess
import threading
import time

import numpy as np

from deployment.model_server.protocol import pack, unpack


class HandControlFault(RuntimeError):
    """A latched hand-only failure, distinct from body feedback or motor IO."""


class RetainedHands:
    """Fence failed hand output while a session retains its body WBC owner."""

    def __init__(self, hands):
        self.hands, self.error = hands, None

    def _failed(self, error):
        if self.error is None:
            self.error = f'{type(error).__name__}: {error}'
            try:
                self.hands.hold()
            except (TimeoutError, RuntimeError, ValueError):
                pass
        raise HandControlFault(self.error) from error

    def read(self):
        if self.error is not None:
            raise HandControlFault(self.error)
        try:
            return self.hands.read()
        except (TimeoutError, RuntimeError, ValueError) as error:
            self._failed(error)

    def publish(self, target):
        if self.error is not None:
            return
        try:
            self.hands.publish(target)
        except (TimeoutError, RuntimeError, ValueError) as error:
            self._failed(error)

    def hold(self):
        try:
            self.hands.hold()
        except (TimeoutError, RuntimeError, ValueError) as error:
            if self.error is None:
                self._failed(error)


class LatestHandCommands:
    """One latest-value mailbox; its thread exclusively owns the ZMQ socket."""

    def __init__(self, context, address):
        self.context, self.address = context, address
        self.lock = threading.Lock()
        self.wake, self.ready, self.stop = (threading.Event() for _ in range(3))
        self.pending = self.error = None
        self.coalesced = self.expired = 0

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.ready.wait(2):
            self.close()
            raise TimeoutError('Revo2 command dispatcher did not bind')
        self.check()

    def check(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError('Revo2 command dispatcher failed') from self.error

    def submit(self, command):
        self.check()
        with self.lock:
            if self.pending is not None:
                self.coalesced += 1
            self.pending = command
            self.wake.set()

    def _flush(self, socket):
        import zmq
        with self.lock:
            if self.pending is None:
                return
            command = self.pending
            now = time.monotonic()
            if command['op'] == 'target' and now - command['anchor_s'] > .1:
                # Do not refresh an old target's timestamp or replay its path.
                self.expired += 1
                command = self.pending = {'op': 'hold', 'anchor_s': now}
            if command['op'] == 'hold':
                command = {**command, 'anchor_s': now}
            try:
                socket.send(pack(command), zmq.NOBLOCK)
            except zmq.Again:
                return  # A subsequent current target or hold replaces this slot.
            self.pending = None
            self.wake.clear()

    def _run(self):
        import zmq
        socket = self.context.socket(zmq.PUSH)
        try:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.CONFLATE, 1)
            socket.bind(self.address)
            self.ready.set()
            while not self.stop.is_set():
                if self.wake.wait(.02):
                    self._flush(socket)
                    self.stop.wait(.002)
        except BaseException as error:
            with self.lock:
                self.error = error
            self.ready.set()
        finally:
            socket.close()

    def close(self):
        self.stop.set()
        self.thread.join(2)
        if self.thread.is_alive():
            raise RuntimeError('Revo2 command dispatcher did not stop')


def worker(args):
    """Private explicit-actuation worker, started only after operator arming."""
    import zmq
    from .revo2 import Revo2
    if not args.execute or os.environ.get("G1_HAND_OWNER_PID") != str(os.getppid()):
        raise RuntimeError("Revo2 worker requires an armed owning deployment process")
    context = zmq.Context()
    states, commands = context.socket(zmq.PUB), context.socket(zmq.PULL)
    for socket in (states, commands):
        socket.setsockopt(zmq.LINGER, 0)
    states.setsockopt(zmq.SNDHWM, 1)
    commands.setsockopt(zmq.CONFLATE, 1)
    try:
        states.bind(f"tcp://127.0.0.1:{args.hand_state_port}")
        commands.connect(f"tcp://127.0.0.1:{args.hand_command_port}")
        with Revo2(actuate=True, transport=args.hand_transport) as hands:
            while True:
                try:
                    values = hands.read()
                except TimeoutError:
                    values = None
                if values is not None:
                    states.send(pack({"hands": np.asarray(values), "anchor_s": time.monotonic()}))
                if commands.poll(5):
                    command = unpack(commands.recv())
                    age = time.monotonic() - float(command["anchor_s"])
                    if age < 0 or not np.isfinite(age):
                        raise ValueError("Invalid Revo2 command timestamp")
                    if age > .1:
                        hands.hold()
                        continue  # Keep the measured worker alive; never replay expired targets.
                    if command.get("op") == "hold":
                        hands.hold()
                    elif command.get("op") == "target":
                        hands.publish(command["target"])
                    else:
                        raise ValueError("Unknown Revo2 command")
                time.sleep(.005)
    finally:
        states.close()
        commands.close()
        context.term()


class OwnedRevo2:
    """Fresh measured snapshots and queue-free explicit 12D command dispatch."""

    def __init__(self, args):
        self.args = args
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = self.error = None
        self.active = False

    def __enter__(self):
        import zmq
        from .application import ROOT, absolute, task_arguments
        self.context = zmq.Context()
        self.commands = LatestHandCommands(self.context, f"tcp://127.0.0.1:{self.args.hand_command_port}")
        try:
            self.commands.start()
        except BaseException:
            self.context.term()
            raise
        environment = os.environ.copy()
        environment.update(G1_HAND_OWNER_PID=str(os.getpid()), CUDA_VISIBLE_DEVICES="",
                           PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        command = [str(absolute(self.args.camera_python)), "-B", "-m", "deployment", "g1",
                   "_hands", self.args.backend, "--execute",
                   "--hand-transport", self.args.hand_transport,
                   "--hand-state-port", str(self.args.hand_state_port),
                   "--hand-command-port", str(self.args.hand_command_port)]
        command += task_arguments(self.args)
        command += ['--config', str(absolute(self.args.config))]
        for override in self.args.set:
            command += ['--set', override]
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True)
        except BaseException:
            self.commands.close()
            self.context.term()
            raise
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()
        return self

    def _receive(self):
        import zmq
        socket = self.context.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.connect(f"tcp://127.0.0.1:{self.args.hand_state_port}")
        try:
            while not self.stop.is_set():
                if socket.poll(20):
                    payload = unpack(socket.recv())
                    values = np.asarray(payload["hands"], np.float32)
                    anchor = float(payload["anchor_s"])
                    if values.shape != (2, 2, 6) or not np.isfinite(values).all():
                        raise ValueError("Invalid measured Revo2 worker payload")
                    with self.lock:
                        self.latest = (values, anchor)
        except BaseException as error:
            with self.lock:
                self.error = error
        finally:
            socket.close()

    def read(self):
        if self.process.poll() is not None:
            raise RuntimeError("Owned Revo2 worker exited")
        self.commands.check()
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Revo2 bridge failed") from self.error
            if self.latest is None:
                raise TimeoutError("Measured Revo2 hands missing: no worker feedback received")
            from .revo2 import HAND_FEEDBACK_MAX_AGE_S
            age = time.monotonic() - self.latest[1]
            if not 0 <= age <= HAND_FEEDBACK_MAX_AGE_S:
                raise TimeoutError(f"Measured Revo2 hands stale: worker_age={age:.3f}s "
                                   f"limit={HAND_FEEDBACK_MAX_AGE_S:.3f}s")
            return self.latest[0].copy()

    def publish(self, target):
        if target is None:
            self.hold()
            return
        self.read()
        target = np.asarray(target, np.float32)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError("Expected finite Revo2 12D joint radians")
        self.commands.submit({"op": "target", "target": target.copy(), "anchor_s": time.monotonic()})
        self.active = True

    def hold(self):
        if self.active:
            self.commands.submit({"op": "hold", "anchor_s": time.monotonic()})
            self.active = False

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join(2)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(3)
        self.commands.close()
        self.context.term()
