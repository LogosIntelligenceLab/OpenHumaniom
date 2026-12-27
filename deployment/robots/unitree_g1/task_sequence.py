"""Operator-selected cyclic tasks without changing the WBC or model clock."""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class TaskChoice:
    id: str
    label: str
    prompt: str
    source_number: int | None = None

    @classmethod
    def from_dict(cls, value):
        task = cls(**value)
        if any(not isinstance(x, str) or not x.strip()
               for x in (task.id, task.label, task.prompt)):
            raise ValueError('Sequence tasks require an id, label and prompt')
        return task


class TaskSequence:
    """Advance only on explicit completion; reset retains the current task."""

    def __init__(self, tasks, *, switch_mode='reset'):
        self.tasks = tuple(TaskChoice.from_dict(task) for task in tasks)
        if not self.tasks:
            raise ValueError('A task sequence needs at least one task')
        if switch_mode not in {'reset', 'continuous'}:
            raise ValueError('Unknown task sequence switch mode')
        self.switch_mode = switch_mode
        self.index = 0
        self.cycle = 1
        self.resetting = False

    @classmethod
    def from_config(cls, config):
        value = config.get('task_sequence')
        if value is None:
            return None
        mode = value.get('switch_mode', 'reset')
        online = config.get('online', {})
        if mode == 'continuous' and (online.get('chunk_mode') != 'rtc' or online.get('rtc_wait', False)):
            raise ValueError('Continuous task switching requires continuous RTC')
        return cls(value['tasks'], switch_mode=mode)

    @property
    def current(self):
        return self.tasks[self.index]

    def status(self, event):
        task = self.current
        return {'event': event, 'position': self.index + 1,
                'task_count': len(self.tasks), 'cycle': self.cycle,
                'task_id': task.id, 'task_name': task.label,
                'source_number': task.source_number, 'prompt': task.prompt}

    def complete(self):
        completed = self.status('completed')
        self.index = (self.index + 1) % len(self.tasks)
        if self.index == 0:
            self.cycle += 1
        return {**completed, 'next_task': self.status('waiting_for_right')}

    def prepare_key(self, event, controller, now, *, task_mode, config):
        """Consume completion, or select the prompt for the existing start path."""
        if not task_mode:
            return event, None
        ready = None
        if self.resetting:
            # Use the existing WBC reset reference, including its committed preview.
            if now < controller.timeline.times[-1] - 1e-8:
                return (None if event == 'right' else event), None
            self.resetting = False
            if controller.error is None:
                ready = self.status('reset_ready')
        if event == 'right' and controller.enabled:
            if self.switch_mode == 'continuous' and self.index + 1 < len(self.tasks):
                controller.switch_task()
                self.complete()
                config['prompt'] = self.current.prompt
                return None, self.status('switched')
            controller.pause(now)
            self.resetting = True
            return None, self.complete()
        if event == 'right' and controller.error is None:
            config['prompt'] = self.current.prompt
        return event, ready

    def after_key(self, event, controller):
        if event == 'right' and controller.enabled:
            return self.status('started')
        if event in {'left', 'home'} and not controller.enabled:
            self.resetting = True
            return self.status('retry_same_task_after_reset')
        return None


def print_task_status(value):
    if value is not None:
        print('G1_TASK_SEQUENCE ' + json.dumps(value, ensure_ascii=False), flush=True)
