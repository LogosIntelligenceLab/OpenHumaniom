"""Nonblocking VLA scheduling around one persistent G1 whole-body controller."""

import math
import time
import numpy as np

from .wbc_timeline import ReferenceTimeline, SequentialReferenceTimeline, RTCReferenceTimeline, RTCWaitReferenceTimeline


class G1OnlineController:
    """One inference in flight; model failures settle references, not the WBC.

    A caller must supply fresh measured feedback and consecutive nominal 50Hz
    ticks. Camera/model waiting never blocks the low-level control callback.
    """

    def __init__(self, client, codec, profile, settings, max_response_age_s, initial_yaw, initial_hands=None):
        self.horizon = getattr(profile, 'horizon', 48)
        expected = {'backend': profile.backend, 'action_kind': 'pose36', 'action_dim': profile.dimension,
                    'horizon': self.horizon, 'action_fps': 30, 'rtc_trained': settings.chunk_mode == 'rtc'}
        if any(client.metadata.get(key) != value for key, value in expected.items()):
            raise ValueError('G1 model-service metadata differs from the physical reference contract')
        execution_rows = self.horizon
        if settings.rtc_execution_steps is not None:
            execution_rows = settings.rtc_prefix_steps + settings.rtc_execution_steps
            if execution_rows > self.horizon:
                raise ValueError('RTC execution window exceeds the native model horizon')
        if not 0 < max_response_age_s < (execution_rows - 1) / 30 - .08 - settings.blend_s:
            raise ValueError('Response age must leave the full committed preview and blend')
        if settings.chunk_mode == 'rtc':
            support = client.metadata.get('rtc_support') or {}
            if (settings.rtc_execution_steps is not None
                    and settings.rtc_execution_steps != support.get('execution_horizon')):
                raise ValueError('Configured fresh RTC rows differ from the checkpoint contract')
            if (not support.get('trained') or support.get('sampler') != 'training_flow'
                    or not support.get('min_prefix_steps', 1) <= settings.rtc_prefix_steps <= support.get('max_prefix_steps', 0)):
                raise ValueError('RTC schedule differs from checkpoint prefix training')
        self.client, self.codec, self.settings = client, codec, settings
        self.hand_dim = profile.hand_dim
        self.timeline = self.new_timeline(initial_yaw, initial_hands)
        self.max_age = max_response_age_s
        self.pending = None
        self.request_prefix = None
        self.last_request = -math.inf
        self.last_observation = -math.inf
        self.enabled = False
        self.generation = 0
        self.dropped = 0
        self.error = None
        self.last_response_age_s = None
        self.last_drop_reason = None
        self.last_client_timing = {}
        self.rtc_retry_after_s = None
        self.request_held_rtc = False

    def new_timeline(self, initial_yaw, initial_hands):
        timeline = {'sequential': SequentialReferenceTimeline, 'rtc': RTCReferenceTimeline}.get(
            self.settings.chunk_mode, ReferenceTimeline)
        if self.settings.rtc_wait:
            timeline = RTCWaitReferenceTimeline
        options = {'horizon': self.horizon} if self.settings.chunk_mode == 'rtc' else {}
        return timeline(self.codec.default[self.codec.to_real], self.hand_dim, initial_yaw,
                        self.settings, initial_hands, **options)

    def wants_observation(self, now_s):
        if not self.enabled or (self.pending is not None and not self.pending.done()):
            return False
        if self.settings.chunk_mode == 'sequential' or self.settings.rtc_wait or self.rtc_retry_after_s is not None:
            return now_s >= self.observation_after_s() - 1e-8
        if self.settings.chunk_mode == 'rtc':
            return True
        return now_s - self.last_request >= self.settings.replan_steps / 30 - 1e-8

    def observation_after_s(self):
        if self.rtc_retry_after_s is not None:
            return max(self.rtc_retry_after_s, self.timeline.execution_end_s, float(self.timeline.times[-1]))
        if self.settings.chunk_mode == 'sequential' or self.settings.rtc_wait:
            return self.timeline.execution_end_s
        return -math.inf

    def enable(self, now_s):
        self.generation += 1
        self.enabled = True
        self.last_request = -math.inf
        self.error = None

    def switch_task(self):
        """Fence the old prompt's reply while keeping the committed RTC reference."""
        self.generation += 1

    def pause(self, now_s):
        self.generation += 1
        self.enabled = False
        self.timeline.settle(now_s)
        self.rtc_retry_after_s = None

    def step(self, now_s, feedback, observation=None, *, feedback_stamp_s):
        if not math.isfinite(now_s):
            raise ValueError('Expected a finite 50Hz controller time')
        if not math.isfinite(feedback_stamp_s) or not 0 <= now_s - feedback_stamp_s <= self.settings.state_max_age_s:
            raise ValueError('G1 measured feedback is stale or invalid')
        if self.pending is not None and self.pending.done():
            pending, self.pending = self.pending, None
            try:
                response = pending.result()
                anchor = float(response['anchor_s'])
                if not math.isfinite(anchor) or abs(anchor - self.request_anchor) > 1e-8:
                    raise ValueError('G1 inference response changed its observation anchor')
                age = now_s - anchor
                self.last_response_age_s = age
                expired = age > self.max_age and self.settings.chunk_mode != 'sequential'
                continuous_rtc = self.settings.chunk_mode == 'rtc' and not self.settings.rtc_wait
                missed_preview = continuous_rtc and age + .08 > (self.settings.rtc_prefix_steps - 1) / 30 + 1e-8
                invalidated = self.request_generation != self.generation or not self.enabled
                self.last_client_timing = dict(response.get('client_timing', {}))
                if invalidated or age < 0 or expired or (missed_preview and not self.request_held_rtc):
                    self.dropped += 1
                    self.last_drop_reason = ('operator_session_invalidated' if invalidated else
                        'future_anchor' if age < 0 else 'reply_expired' if expired else 'rtc_preview_expired')
                    if not invalidated and age >= 0 and continuous_rtc and (expired or missed_preview):
                        # The old suffix belongs to its original clock. Let its
                        # committed reference finish, then sample fresh images
                        # and state from the held endpoint for a new request.
                        self.rtc_retry_after_s = now_s
                else:
                    if self.request_prefix is not None and not np.array_equal(
                            np.asarray(response['actions'])[:len(self.request_prefix)], self.request_prefix):
                        raise ValueError('RTC model changed committed physical action prefix')
                    if self.request_held_rtc:
                        self.timeline.accept_held(response['actions'], anchor, *self.request_frame, now_s)
                        # Stay in the known wait-and-resume path if this reply
                        # still would have missed the continuous splice point.
                        self.rtc_retry_after_s = now_s if missed_preview else None
                    else:
                        self.timeline.accept(response['actions'], anchor, *self.request_frame, now_s)
                    if 'client_received_monotonic_s' in response:
                        self.last_client_timing['action_receive_to_accept_s'] = time.monotonic() - response['client_received_monotonic_s']
                    self.last_drop_reason = None
            except Exception as error:
                if self.request_generation != self.generation or not self.enabled:
                    # An invalidated request cannot rewrite an operator reset
                    # or the powered recovery trajectory, even if it failed.
                    self.dropped += 1
                    self.last_drop_reason = 'invalidated_request_error'
                else:
                    self.error = f'{type(error).__name__}: {error}'
                    self.pause(now_s)
        if self.wants_observation(now_s) and observation is not None:
            anchor = float(observation['anchor_s'])
            if not math.isfinite(anchor) or not 0 <= now_s - anchor <= self.settings.camera_max_age_s:
                raise ValueError('G1 observation anchor is stale or invalid')
            if anchor > self.last_observation and anchor >= self.observation_after_s() - 1e-8:
                self.request_anchor = anchor
                self.request_frame = self.timeline.frame(anchor)
                self.request_generation = self.generation
                self.request_held_rtc = self.rtc_retry_after_s is not None
                self.request_prefix = None
                context = None
                if self.settings.chunk_mode == 'rtc':
                    from humaniom.data.action.unitree_g1_pose import relative_reference
                    self.request_prefix = relative_reference(self.timeline.sample(
                        anchor + np.arange(self.settings.rtc_prefix_steps) / 30))
                    context = {'prefix': self.request_prefix.copy()}
                try:
                    self.pending = self.client.submit(observation, context)
                except Exception as error:
                    self.error = f'{type(error).__name__}: {error}'
                    self.pause(now_s)
                self.last_request, self.last_observation = now_s, anchor
        offsets = getattr(self.codec, 'reference_steps', None)
        reference = (self.timeline.window(now_s) if offsets is None else
                     self.timeline.sample(now_s + np.asarray(offsets) / 50))
        output = self.codec.step(reference[:, :36], timestamp_s=now_s, **feedback)
        return {**output, 'hand_target': self.timeline.sample([now_s])[0, 36:].copy(),
                'reference': reference, 'enabled': self.enabled, 'error': self.error,
                'accepted_chunks': self.timeline.accepted, 'dropped_chunks': self.dropped}
