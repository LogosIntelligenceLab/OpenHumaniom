"""Bounded terminal capture with inherited interactive stdin and exit status."""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback


class BoundedLog:
    def __init__(self, directory, max_bytes=1024*1024, backups=3):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/'terminal.log';self.max_bytes=max_bytes;self.backups=backups

    def write(self, data):
        with (self.directory/'terminal.lock').open('ab') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            while data:
                size=self.path.stat().st_size if self.path.exists() else 0
                if size>=self.max_bytes:
                    for n in range(self.backups,0,-1):
                        src=self.path if n==1 else self.directory/f'terminal.log.{n-1}'
                        dst=self.directory/f'terminal.log.{n}'
                        if src.exists():src.replace(dst)
                    size=0
                count=min(len(data),self.max_bytes-size)
                with self.path.open('ab') as stream:stream.write(data[:count])
                data=data[count:]


def run_logged(command,directory,console=None,*,persist=True):
    """Read child output independently; the child retains the original stdin TTY."""
    log=BoundedLog(directory) if persist else None
    failure_tail=b''
    def record(data):
        if log is None:
            return
        try:log.write(data)
        except OSError as error:
            print(f'TERMINAL_LOG_WRITE_FAILED {error}',file=sys.stderr)
    record(f'\nSESSION {datetime.datetime.now().astimezone().isoformat()} pid={os.getpid()} command={command!r}\n'.encode())
    if console is None:
        if log is not None:
            print(f'TERMINAL_LOG {log.path} (1MiB x4, rotating)',flush=True)
    else:
        console.persist_log=persist
        if log is not None:
            from deployment.robots.unitree_g1.operator_console import TaskSpeech
            try:console.speaker=TaskSpeech(record,console.emit)
            except Exception:
                record(('TASK_SPEECH_ERROR '+traceback.format_exc()).encode())
                console.speaker=None
            console.emit(f'Detailed log: {log.path} (rotating).')
            if console.speaker is None or not console.speaker.available:
                console.emit('Voice unavailable. Text updates remain active.')
        console.emit(f'Loading model and warming up {len(console.tasks)} tasks. Please wait.')
    try:
        child=subprocess.Popen(command,stdin=None,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    except OSError:
        if console is None:raise
        record(traceback.format_exc().encode())
        console.emit('Could not start inference.')
        console.close()
        return 1
    display_failed=False
    while True:
        try:
            data=os.read(child.stdout.fileno(),8192)
            if not data:break
            if persist:
                record(data)
            elif console is not None:
                failure_tail=(failure_tail+data)[-4096:]
            try:
                if console is None:sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
                elif not display_failed:
                    try:console.feed(data)
                    except Exception:
                        record(('OPERATOR_DISPLAY_ERROR '+traceback.format_exc()).encode())
                        display_failed=True
                        print('Status display unavailable. Inference continues.',flush=True)
            except BrokenPipeError:pass
        except KeyboardInterrupt:
            # The existing foreground process group also receives Ctrl-C.
            if console is not None:console.cancelled=True
            continue
    code=child.wait();record(f'\nSESSION_EXIT {datetime.datetime.now().astimezone().isoformat()} returncode={code}\n'.encode())
    if console is not None:
        if not persist and code not in (0, 130, -2) and not console.cancelled:
            import re
            excerpt=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', failure_tail.decode(errors='replace')).strip()
            if excerpt:
                print(excerpt, file=sys.stderr, flush=True)
        try:console.finish(code)
        except Exception:record(('OPERATOR_DISPLAY_ERROR '+traceback.format_exc()).encode())
        finally:
            try:console.close()
            except Exception:record(('OPERATOR_CLEANUP_ERROR '+traceback.format_exc()).encode())
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir',default='runs/inference/unitree_g1/logs')
    parser.add_argument('--no-persist', action='store_true', help='Disable persistent logs and task speech')
    parser.add_argument('--single-task-label', help='Display name for an individual robot task')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command
    if command[:1]==['--']:command=command[1:]
    if not command:parser.error('Expected the original inference command after --')
    console=None
    try:
        from deployment.robots.unitree_g1.operator_console import for_sequence_command
        console=for_sequence_command(command,Path(__file__).resolve().parents[2])
    except (OSError,ValueError,KeyError,argparse.ArgumentError):
        pass  # Output preferences must not introduce a startup gate.
    g1_execution = ('--execute' in command and '--print-command' not in command
                    and any(command[i:i+4] in (['-m','deployment','g1','route'], ['-m','deployment','g1','launch'])
                            for i in range(len(command)-3)))
    if console is None and g1_execution and args.single_task_label:
        from deployment.robots.unitree_g1.operator_console import SingleTaskConsole
        console = SingleTaskConsole(args.single_task_label)
    key_events = g1_execution and sys.stdin.isatty() and sys.stdout.isatty()
    if key_events:
        # Request key-up and focus events. Plain terminals send single-key taps.
        print('\x1b[>11u\x1b[?1004h',end='',flush=True)
    try:
        code=run_logged(command,args.log_dir,console,persist=not args.no_persist)
    finally:
        if key_events:
            print('\x1b[?1004l\x1b[<u',end='',flush=True)
    raise SystemExit(code if code>=0 else 128-code)


if __name__=='__main__':main()
