"""Quantization noise filter.

Simulates ADC/encoder resolution limits by rounding observation values to the
nearest multiple of a fixed step size.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class QuantizationNoise(BaseNoiseFilter):
    """Rounds observation values to the nearest grid step.

    Args:
        key:       Observation dict key to quantise.
        step_size: Resolution of the quantisation grid (same units as the key).
                   Must be positive.

    Raises:
        ValueError: If ``step_size`` is not positive.
    """

    def __init__(self, key: str, step_size: float) -> None:
        """Initialise quantisation filter."""
        if step_size <= 0:
            raise ValueError(f"step_size must be positive, got {step_size}")
        self.key = key
        self.step_size = step_size

    def reset(self, rng: np.random.Generator) -> None:
        """No-op for quantisation (deterministic).

        Args:
            rng: Unused.
        """
        _ = rng  # intentionally unused — quantisation is deterministic

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Quantise ``obs[key]`` to the nearest multiple of :attr:`step_size`.

        Args:
            obs:   Observation dict.  Must contain :attr:`key`.
            state: Unused by this filter.

        Returns:
            Shallow-copied dict with ``obs[key]`` quantised.

        Raises:
            KeyError: If :attr:`key` is not present in ``obs``.
        """
        _ = state  # intentionally unused
        if self.key not in obs:
            raise KeyError(
                f"Key '{self.key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        result = dict(obs)
        result[self.key] = np.round(result[self.key] / self.step_size) * self.step_size
        return result
