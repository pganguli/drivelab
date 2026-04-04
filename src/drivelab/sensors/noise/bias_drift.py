"""Additive random-walk (bias drift) noise filter.

Models slowly drifting sensor bias — characteristic of MEMS accelerometers and
gyroscopes.  The bias performs a Gaussian random walk at each call to
:meth:`apply`, producing a time-correlated offset.

This is the dominant long-term IMU error source described by the Allan variance
deviation at the random-walk operating point.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class BiasDrift(BaseNoiseFilter):
    """Additive slow-drift bias on one observation key.

    The bias ``b`` evolves as a Gaussian random walk:

    .. math::

        b_{t+1} = b_t + \\mathcal{N}(0,\\ \\text{rate})

    and is added to ``obs[key]`` on each call to :meth:`apply`.

    Args:
        key:  Observation dict key to corrupt.
        rate: Standard deviation of the random-walk step (same units/step).

    Raises:
        ValueError: If ``rate`` is negative.
    """

    def __init__(self, key: str, rate: float) -> None:
        """Initialise with the target key and random-walk step size."""
        if rate < 0:
            raise ValueError(f"rate must be non-negative, got {rate}")
        self.key = key
        self.rate = rate
        self._rng: np.random.Generator | None = None
        self._bias: np.ndarray | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """Reset the bias to zero and store the RNG.

        Args:
            rng: Independent random generator for this filter instance.
        """
        self._rng = rng
        self._bias = None  # initialised lazily on first apply()

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Step the random-walk bias and add it to ``obs[key]``.

        Args:
            obs:   Observation dict.  Must contain :attr:`key`.
            state: Unused by this filter.

        Returns:
            Shallow-copied dict with drifting bias added to ``obs[key]``.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
            KeyError:     If :attr:`key` is not present in ``obs``.
        """
        _ = state  # intentionally unused
        if self._rng is None:
            raise RuntimeError("BiasDrift.reset() must be called before apply().")
        if self.key not in obs:
            raise KeyError(
                f"Key '{self.key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        value = obs[self.key]
        shape = np.shape(value)

        # Initialise bias to zero matching value shape
        if self._bias is None:
            self._bias = np.zeros(shape, dtype=np.float64)

        self._bias = self._bias + self._rng.normal(0.0, self.rate, shape)
        result = dict(obs)
        result[self.key] = value + self._bias
        return result
