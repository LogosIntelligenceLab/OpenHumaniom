"""Action clean-end time coordinates shared by RTC training and sampling."""

from __future__ import annotations


def rtc_clean_action_timestep(
    num_train_timesteps: int,
    *,
    uses_absolute_timesteps: bool = False,
) -> float:
    """Map physical clean sigma=0 into the model's action time coordinates.

    A descending schedule embeds N-1 at its nearest clean endpoint; index zero
    is the noisiest endpoint. Absolute-sigma/shared schedules embed physical
    time directly and therefore use zero. Suffix time semantics never change.
    """
    if type(num_train_timesteps) is not int or num_train_timesteps < 2:
        raise ValueError("RTC requires num_train_timesteps >= 2")
    return 0.0 if uses_absolute_timesteps else float(num_train_timesteps - 1)
