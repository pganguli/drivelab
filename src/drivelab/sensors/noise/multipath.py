"""Multipath and reflection noise filter.

Simulates GPS/radar multipath effects: occasionally a measurement is shifted
by a large random offset (a ``jump``), modelling reflected signal paths.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class MultipathNoise(BaseNoiseFilter):
    """Occasional large-amplitude jumps in one observation key.

    With probability :attr:`prob` on each call to :meth:`apply`, the value at
    :attr:`key` is shifted by a sample from ``N(0, jump_std)``.

    Args:
        key:       Observation dict key to corrupt.
        prob:      Probability of a multipath event per step (0-1).
        jump_std:  Standard deviation of the jump amplitude (same units as key).

    Raises:
        ValueError: If ``prob`` is not in ``[0, 1]`` or ``jump_std`` is negative.
    """

    def __init__(self, key: str, prob: float, jump_std: float) -> None:
        """Initialise multipath noise filter."""
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        if jump_std < 0:
            raise ValueError(f"jump_std must be non-negative, got {jump_std}")
        self.key = key
        self.prob = prob
        self.jump_std = jump_std
        self._rng: np.random.Generator | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """Store the RNG.

        Args:
            rng: Independent random generator.
        """
        self._rng = rng

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Potentially apply a multipath jump to ``obs[key]``.

        Args:
            obs:   Observation dict.  Must contain :attr:`key`.
            state: Unused by this filter.

        Returns:
            Shallow-copied dict, possibly with a large jump in ``obs[key]``.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            KeyError:     If :attr:`key` is not present in ``obs``.
        """
        _ = state  # intentionally unused
        if self._rng is None:
            raise RuntimeError("MultipathNoise.reset() must be called before apply().")
        if self.key not in obs:
            raise KeyError(
                f"Key '{self.key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        result = dict(obs)
        if self._rng.random() < self.prob:
            value = result[self.key]
            jump = self._rng.normal(0.0, self.jump_std, np.shape(value))
            result[self.key] = value + jump
        return result
