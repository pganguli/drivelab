"""Random dropout noise filter.

Simulates sensor packet loss or beam blockage by zeroing out a random subset
of elements in the target observation key at each timestep.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class Dropout(BaseNoiseFilter):
    """Zeros a random fraction of elements in ``obs[key]`` at each step.

    Args:
        key:           Observation dict key to corrupt.
        dropout_prob:  Probability of zeroing each individual element (0-1).
        fill_value:    Value to substitute for dropped elements (default ``0.0``).

    Raises:
        ValueError: If ``dropout_prob`` is not in ``[0, 1]``.
    """

    def __init__(
        self,
        key: str,
        dropout_prob: float,
        fill_value: float = 0.0,
    ) -> None:
        """Initialise dropout filter."""
        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError(f"dropout_prob must be in [0, 1], got {dropout_prob}")
        self.key = key
        self.dropout_prob = dropout_prob
        self.fill_value = fill_value
        self._rng: np.random.Generator | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """Store the RNG for use in :meth:`apply`.

        Args:
            rng: Independent random generator.
        """
        self._rng = rng

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Zero out random elements of ``obs[key]``.

        Args:
            obs:   Observation dict.  Must contain :attr:`key`.
            state: Unused by this filter.

        Returns:
            Shallow-copied dict with random elements replaced by :attr:`fill_value`.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            KeyError:     If :attr:`key` is not present in ``obs``.
        """
        _ = state  # intentionally unused
        if self._rng is None:
            raise RuntimeError("Dropout.reset() must be called before apply().")
        if self.key not in obs:
            raise KeyError(
                f"Key '{self.key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        value = np.asarray(obs[self.key], dtype=np.float64)
        mask = self._rng.random(value.shape) < self.dropout_prob
        corrupted = np.where(mask, self.fill_value, value)
        result = dict(obs)
        result[self.key] = corrupted
        return result
