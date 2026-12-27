"""Shared inference loop for Humaniom ACone TCP14 and UR-Sharpa TCP56."""

import numpy as np
import torch

from humaniom.runtime.rtc import rtc_request


class NativeJointPolicy:
    prepared_observations = True

    def reset(self):
        pass

    def warmup_observation(self, obs):
        return obs

    def _predict(self, prepared, context=None):
        state, video, prepared_inputs = prepared
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in prepared_inputs.items()}
        prefix = None
        if not self.use_state and any(k in inputs for k in ('state','state_dim_mask','has_state','state_token_mask')):
            raise ValueError('State is forbidden at the state-free policy boundary')
        if context is not None:
            prefix = rtc_request(context, 48, self.rtc_support, action_dim=self.action_dim)['prefix']
            inputs['committed_action_prefix'] = self.encode_prefix(prefix, state)
            inputs['committed_action_prefix_lengths'] = torch.tensor([len(prefix)], device=self.device)
        views = torch.tensor([self.view_ids], device=self.device).repeat_interleave(17, dim=1)
        video = video.to(self.device).repeat_interleave(17, dim=2)
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        with torch.inference_mode(), self.acceleration.request():
            result = self.model.generate_actions(video, video_view_indices=views, **inputs,
                num_inference_steps=2, generator=rng, return_predicted_video=False).action_values
        if result.shape != (1, 48, self.action_width):
            raise ValueError('Unexpected Unified model action shape')
        normalized = result[0].float().cpu().numpy()
        if not np.isfinite(normalized).all():
            raise ValueError('Invalid Unified model action')
        actions = self.decode(normalized, state, prefix)
        if prefix is not None:
            actions[:len(prefix)] = prefix
        if not np.isfinite(actions).all():
            raise ValueError('Invalid decoded robot action')
        return actions

    def predict(self, obs):
        return self._predict(self.prepare(obs))

    def predict_rtc(self, obs, rtc):
        return self._predict(self.prepare(obs), rtc)

    def predict_prepared(self, prepared):
        return self._predict(prepared)

    def predict_prepared_rtc(self, prepared, rtc):
        return self._predict(prepared, rtc)
