"""SSH terminal keys compatible with the LogosVLA episode controls."""

import os
import re
import select
import sys
import termios
import time
import tty

KEYS = {b"d": "right", b"a": "left", b"h": "home", b"q": "stop",
        b"\x03": "stop", b"\x1b[C": "right", b"\x1b[D": "left", b"\x1b": "stop"}


class Keyboard:
    def __init__(self, extra_keys=None, *, nonblocking_escape=False, report_key_events=False):
        self.keys = {**KEYS, **(extra_keys or {})}
        self.nonblocking_escape = nonblocking_escape
        self.report_key_events = report_key_events
        self.terminal_key_events = False
        self.escape_pending = None
        self.escape_started = None

    def __enter__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("Episode control requires an interactive terminal")
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        if self.report_key_events:
            print("\x1b[?u", end="", flush=True)
        return self

    def __exit__(self, *error):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)

    def clear_pending(self):
        """Require a fresh operator key after a manual start boundary."""
        termios.tcflush(self.fd, termios.TCIFLUSH)
        self.escape_pending = self.escape_started = None

    def report_event(self, value):
        if value == b'\x1b[0n':
            return 'terminal_alive'
        if value == b'\x1b[O':
            return 'terminal_focus_lost'
        if value == b'\x1b[I':
            return None
        flags = re.fullmatch(rb'\x1b\[\?(\d+)u', value)
        if flags is not None:
            self.terminal_key_events = int(flags[1]) & 10 == 10
            return None
        match = re.fullmatch(rb'\x1b\[(\d+)(?::\d+(?::\d+)?)?(?:;(\d+)(?::([123]))?)?([uABCD])', value)
        if match is None:
            return None
        number, modifiers, kind, terminal = match.groups()
        modifiers = int(modifiers or 1) - 1
        if terminal == b'u' and 0 <= int(number) <= 255:
            key = bytes([int(number)]).lower()
            if key == b'c' and modifiers == 4:
                return ('stop', 'press') if kind in (None, b'1') else None
            if key == b'\x1b' and not modifiers:
                return ('stop', 'press') if kind in (None, b'1') else None
        elif terminal in b'ABCD' and number == b'1':
            key = b'\x1b[' + terminal
        else:
            return None
        if modifiers & ~(1 | 64 | 128):
            return None
        action = self.keys.get(key)
        if action:
            return action, {None: 'press', b'1': 'press', b'2': 'repeat', b'3': 'release'}[kind]
        return None

    def poll(self):
        if self.escape_pending is not None:
            value = self.escape_pending
        else:
            if not select.select([self.fd], [], [], 0)[0]:
                return None
            value = os.read(self.fd, 1)
        if value == b"":
            return "stop"
        if value == b"\x1b" and self.escape_started is None:
            self.escape_started = time.monotonic()
        if value.startswith(b"\x1b"):
            def incomplete():
                if len(value) < 3:
                    return True
                return (self.report_key_events and value.startswith(b'\x1b[')
                        and len(value) < 32 and not 0x40 <= value[-1] <= 0x7e)

            while incomplete():
                if not select.select([self.fd], [], [], 0 if self.nonblocking_escape else .03)[0]:
                    break
                next_byte = os.read(self.fd, 1)
                if not next_byte:
                    return 'stop'
                value += next_byte
            if (self.nonblocking_escape and incomplete()
                    and time.monotonic() - self.escape_started < .03):
                self.escape_pending = value
                return None
            self.escape_pending = self.escape_started = None
        # Application-cursor terminals send SS3 instead of CSI for arrows.
        if len(value) == 3 and value[:2] == b"\x1bO" and value[2:] in b"ABCD":
            value = b"\x1b[" + value[2:]
        if value in self.keys:
            action = self.keys[value]
            if self.terminal_key_events and value in (b'\x1b[A', b'\x1b[B', b'\x1b[C', b'\x1b[D'):
                return action, 'press'
            return action
        if self.report_key_events and value.startswith(b'\x1b['):
            return self.report_event(value)
        return self.keys.get(value.lower()) if len(value) == 1 else None
