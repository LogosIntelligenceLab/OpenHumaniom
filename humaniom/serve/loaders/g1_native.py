"""G1 adapters for Humaniom inference, normalization and RTC."""

from pathlib import Path


from humaniom.serve.g1_contract import BACKEND, PROFILES, validate_observation


class NativePolicy:
    """A raw observation -> native-clock chunk adapter; never sends robot commands."""

    def __init__(self, backend, predict, reset):
        self.profile = PROFILES[backend]
        self._predict, self.reset = predict, reset

    def predict(self, observation, rtc=None):
        obs = validate_observation(observation, self.profile)
        return self.profile.validate(self._predict(obs, rtc))


def load(backend, checkpoint, device, spec):
    """Load the G1 household policy for the native runtime."""
    if backend != BACKEND or not spec.get("household_humaniom") or spec.get("model_family"):
        raise ValueError("Expected the G1 humaniom model")
    from .g1_policy import load_policy
    return load_policy(backend, Path(checkpoint), device, spec)
