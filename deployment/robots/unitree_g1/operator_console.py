"""Concise sequence feedback beside the existing, fully recorded child output."""

import argparse
import codecs
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading


TEXT = json.loads((Path(__file__).resolve().parents[3] /
    'configs/inference/humanoid/operator_text.json').read_text(encoding='utf-8'))['console']


class TaskSpeech:
    """Offline workstation speech; neither synthesis nor playback blocks control."""

    def __init__(self, record, warning):
        self.record, self.warning = record, warning
        self.engine, self.player = shutil.which('espeak-ng'), shutil.which('paplay')
        self.available = bool(self.engine and self.player)
        self.queue = queue.Queue(maxsize=1)
        self.closed = threading.Event()
        self.processes = ()
        self.warned = False
        self.thread = threading.Thread(target=self._run, name='g1-task-speech', daemon=True)
        if self.available:
            self.thread.start()

    def say(self, text):
        if not self.available or self.closed.is_set():
            return
        try:
            self.queue.put_nowait(text)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(text)
            except queue.Full:
                pass

    def _stop_players(self):
        for process in self.processes:
            if process.poll() is None:
                process.terminate()

    def _play(self, text):
        with tempfile.TemporaryFile() as errors:
            engine = subprocess.Popen([self.engine, '--stdout', '-v', 'en-us', '-s', '160', text],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
            self.processes = (engine,)
            try:
                player = subprocess.Popen([self.player], stdin=engine.stdout,
                    stdout=subprocess.DEVNULL, stderr=errors)
                engine.stdout.close()
                self.processes = (engine, player)
                if self.closed.is_set():
                    self._stop_players()
                codes = [player.wait(timeout=12), engine.wait(timeout=2)]
                if any(codes) and not self.closed.is_set():
                    errors.seek(0)
                    raise RuntimeError(errors.read(4000).decode(errors='replace') or str(codes))
            finally:
                self._stop_players()
                for process in self.processes:
                    try:
                        process.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                self.processes = ()

    def _run(self):
        while not self.closed.is_set():
            text = self.queue.get()
            if text is None:
                return
            try:
                self._play(text)
            except Exception as error:
                self.record(('TASK_SPEECH_ERROR '+repr(error)+'\n').encode())
                if not self.warned and not self.closed.is_set():
                    self.warning('Voice unavailable. See log; text updates remain active.')
                    self.warned = True

    def close(self):
        self.closed.set()
        self._stop_players()
        try:
            self.queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        if self.available:
            self.thread.join(timeout=1)


def write_console_line(text):
    # Keyboard raw mode disables terminal newline translation on the shared TTY.
    # An explicit carriage return keeps summaries at column zero in that mode.
    print(text, end='\r\n' if sys.stdout.isatty() else '\n', flush=True)


class SequenceConsole:
    """Keep raw diagnostics in the caller's log; summarize operator events only."""

    def __init__(self, tasks, *, switch_mode='reset', speaker=None, write=None):
        self.tasks = tasks
        self.switch_mode = switch_mode
        self.speaker = speaker
        self.write = write or write_console_line
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.buffer = ''
        self.last = None
        self.problem = None
        self.selected_task = None
        self.cancelled = False
        self.persist_log = True
        self.output_lock = threading.Lock()

    def emit(self, text, *, speak=False, speech_text=None):
        if not self.persist_log:
            text = text.replace(' See log.', '').replace('; see log.', '.')
        with self.output_lock:
            if text == self.last:
                return
            self.last = text
            self.write(text)
        if speak and self.speaker:
            self.speaker.say((speech_text or text).replace('Task #', 'Task '))

    def issue(self, text):
        if self.problem != text:
            self.problem = text
            self.emit(text, speak=True)

    @staticmethod
    def task(value):
        number = value.get('source_number') or value.get('position')
        task_id = value.get('task_id', '')
        labels = TEXT['task_labels']
        label = labels.get(task_id) or value.get('task_name') or str(task_id).replace('_', ' ').strip()
        title = TEXT['task'].format(number=number, label=label)
        count, position = value.get('task_count', 0), value.get('position')
        if count > 1 and isinstance(position, int) and 1 <= position <= count:
            if value.get('task_name'):
                title = TEXT['task'].format(number=number, label=value['task_name'])
            return TEXT['sequence_position'].format(position=position, count=count, title=title)
        return title

    def feed(self, data):
        self.buffer += self.decoder.decode(data)
        for probe in ('\x1b[?u', '\x1b[5n'):
            if probe in self.buffer:
                if sys.stdout.isatty():
                    sys.stdout.write(probe)
                    sys.stdout.flush()
                self.buffer = self.buffer.replace(probe, '')
        lines = re.split(r'[\r\n]', self.buffer)
        self.buffer = lines.pop()[-65536:]
        for line in lines:
            self.line(re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', line).strip())

    def line(self, line):
        if line.startswith('G1_TASK_SEQUENCE '):
            try:
                value = json.loads(line[len('G1_TASK_SEQUENCE '):])
            except ValueError:
                return
            task, event = self.task(value), value.get('event')
            if event in {'started', 'switched'}:
                self.selected_task = task
                self.problem = None
                number = value.get('source_number') or value.get('position')
                spoken = str(value.get('task_id', '')).replace('_', ' ').strip()
                position = value.get('position')
                if self.switch_mode == 'continuous' and isinstance(position, int) and 0 < position < len(self.tasks):
                    next_task = self.tasks[position]
                    line = TEXT['started_continuous'].format(
                        task=task, number=next_task['source_number'], label=next_task['label'])
                else:
                    line = TEXT['started'].format(task=task)
                self.emit(line, speak=True,
                          speech_text=f'Starting Task {number}: {spoken.capitalize()}.')
            elif event == 'completed':
                self.selected_task = self.task(value['next_task'])
                self.emit(TEXT['completed'].format(task=task, next_task=self.selected_task))
            elif event == 'retry_same_task_after_reset':
                self.selected_task = task
                self.emit(TEXT['retry'].format(task=task))
            elif event in {'waiting_for_right', 'reset_ready'}:
                self.selected_task = task
                suffix = TEXT['start_suffix'] if event == 'reset_ready' else ''
                self.emit(TEXT['waiting'].format(task=task, suffix=suffix))
        elif line.startswith('MIMIC_VLA_STATUS '):
            try:
                value = json.loads(line[len('MIMIC_VLA_STATUS '):])
            except ValueError:
                return
            if value.get('event') == 'mode' and value.get('mode') == 'wbc' and value.get('phase') == 'not_in_vla_mode':
                self.emit(TEXT['velocity'])
            if value.get('phase') == 'rtc_retry_current_observation':
                self.issue(TEXT['rtc_retry'])
            if value.get('error'):
                text = ('RTC reference mismatch. VLA paused; WBC active. See log.'
                    if 'prefix' in value['error'].lower() else
                    'Model request failed. VLA paused; WBC active. See log.')
                self.issue(text)
        elif line.startswith('MIMIC_CAMERA_RESET:'):
            self.issue('Camera unavailable. VLA reset; WBC active. M selects velocity.')
        elif line.startswith('MIMIC_TIMING_RECOVERED:'):
            try:
                timing = json.loads(line[line.index('{'):])
                stages = timing.get('previous_tick', {})
                names = TEXT['stages']
                stage = max(names, key=lambda name: stages.get(name, 0.))
                detail = TEXT['late'].format(delay=timing['lateness_s'] * 1000, stage=names[stage],
                                             duration=stages.get(stage, 0.) * 1000)
            except (ValueError, KeyError, TypeError):
                detail = TEXT['overrun']
            self.issue(TEXT['paused'].format(detail=detail))
        elif line.startswith('MIMIC_FEEDBACK_FAULT '):
            self.issue('Body feedback failed. Session stopping; see log.')
        elif line.startswith('MIMIC_COMMAND_GAP_DIAGNOSTIC '):
            self.issue('Body command timed out. Session stopping; see log.')
        elif line.startswith('MIMIC_SESSION_ERROR '):
            self.issue('Robot control error. Session stopping; see log.')
        elif line.startswith('MIMIC_HAND_FAULT') or line.startswith('MIMIC_HAND_RECOVERY'):
            self.issue('Hand feedback failed. Body reset remains active; see log.')
        elif line.startswith('MIMIC_CONTROL_MODE:'):
            if line.endswith('velocity'):
                self.emit(TEXT['velocity'])
            elif self.selected_task:
                self.emit(TEXT['vla_task'].format(task=self.selected_task))
            else:
                self.emit(TEXT['vla_ready'])
        elif line.startswith('MIMIC_LOCKED:'):
            self.emit('Standing. Press M for velocity, then M for VLA.')
        elif line.startswith('G1_MODEL_CONNECTION_WARMUP '):
            self.emit('Model ready. Initializing robot control.')
        elif 'KeyboardInterrupt' in line:
            self.cancelled = True
        elif 'unregister_netdevice:' in line and 'wristusb' in line:
            self.issue('Wrist USB interface is busy. See log.')

    def finish(self, code):
        if self.buffer.strip():
            self.line(self.buffer.strip())
        if self.cancelled or code in (130, -2):
            self.emit('Session cancelled.')
        elif code:
            self.emit(f'Robot session exited (code {code}). See log.')
        else:
            self.emit('Session ended.')

    def close(self):
        if self.speaker:
            self.speaker.close()


class SingleTaskConsole(SequenceConsole):
    """Show the selected route without introducing sequence-completion controls."""

    def __init__(self, label, **kwargs):
        super().__init__([label], **kwargs)
        self.selected_task = label
        self.running = False

    def line(self, line):
        super().line(line)
        if not line.startswith('MIMIC_VLA_STATUS '):
            return
        try:
            status = json.loads(line[len('MIMIC_VLA_STATUS '):])
        except ValueError:
            return
        active = bool(status.get('vla_enabled'))
        if active and not self.running and not status.get('error'):
            self.emit(TEXT['single_running'].format(task=self.selected_task))
        elif status.get('phase') == 'paused' and (self.running or status.get('event') in ('left', 'home')):
            self.emit(TEXT['single_paused'].format(task=self.selected_task))
        self.running = active


def for_sequence_command(command, root):
    """Select the executing task sequence from the same config as the launcher."""
    marker = ['-m', 'deployment', 'g1']
    if '--execute' not in command or '--print-command' in command:
        return None
    for i in range(len(command) - len(marker)):
        if command[i:i + len(marker)] == marker:
            args = command[i + len(marker):]
            break
    else:
        return None
    root = Path(root)
    config_path, overrides, sequence = None, [], None
    if args and args[0] == 'launch':
        parser = argparse.ArgumentParser(add_help=False, exit_on_error=False, allow_abbrev=False)
        parser.add_argument('--config')
        parser.add_argument('--set', action='append', default=[])
        options, _ = parser.parse_known_args(args[1:])
        config_path, overrides = options.config, options.set
    if config_path:
        from humaniom.config.structured import load_structured_config
        config = load_structured_config(root / config_path, overrides, strict_overrides=True)
        sequence = config.get('task_sequence')
    return SequenceConsole(sequence['tasks'], switch_mode=sequence.get('switch_mode', 'reset')) if sequence else None
