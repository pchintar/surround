"""Couple all AR stochastic draws under an opt-in yaw coordinate change."""
import os

ENV = "SURROUND_WORLDGAUGE_YAW_QUARTERS"


def yaw_shift(width, quarters):
    if quarters % 4 == 0:
        return 0
    if width % 4:
        raise ValueError(f"width {width} not divisible by four")
    return -(width // 4) * (quarters % 4)


def couple_noise(noise):
    quarters = int(os.environ.get(ENV, "0"))
    shift = yaw_shift(noise.shape[-1], quarters)
    # The zero-yaw path is literally the upstream tensor, without copying.
    return noise.roll(shifts=shift, dims=-1) if shift else noise
