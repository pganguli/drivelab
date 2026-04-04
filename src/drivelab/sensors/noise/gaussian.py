"""Independent Gaussian (white) noise filter.

Adds zero-mean normally-distributed noise to one key in the observation dict.
Compose multiple :class:`GaussianNoise` instances to corrupt several keys.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class GaussianNoise(BaseNoiseFilter):
    """Adds IID Gaussian noise to a scalar or array entry in the observation dict.

    Args:
        key: Observation dict key whose value will be corrupted.
        std: Standard deviation of the noise in the same units as the value.

    Raises:
        ValueError: If ``std`` is negative.

    Example::

        filter_ = GaussianNoise(key="ranges", std=0.01)
        filter_.reset(rng)
        noisy_obs = filter_.apply({"ranges": raw_ranges})
    """

    def __init__(self, key: str, std: float) -> None:
        """Initialise with the target key and noise standard deviation."""
        if std < 0:
            raise ValueError(f"std must be non-negative, got {std}")
        self.key = key
        self.std = std
        self._rng: np.random.Generator | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """Store the RNG for use in :meth:`apply`.

        Args:
            rng: Independent random generator for this filter instance.
        """
        self._rng = rng

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Add Gaussian noise to ``obs[key]``.

        Args:
            obs:   Observation dict.  Must contain :attr:`key`.
            state: Unused by this filter.

        Returns:
            Shallow-copied dict with ``obs[key]`` corrupted by Gaussian noise.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            KeyError:     If :attr:`key` is not present in ``obs``.
        """
        _ = state  # intentionally unused
        if self._rng is None:
            raise RuntimeError("GaussianNoise.reset() must be called before apply().")
        if self.key not in obs:
            raise KeyError(
                f"Key '{self.key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        result = dict(obs)
        value = result[self.key]
        noise = self._rng.normal(0.0, self.std, np.shape(value))
        result[self.key] = value + noise
        return result
