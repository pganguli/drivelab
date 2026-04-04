"""Abstract base class for sensor noise filters.

Noise filters form a **chain-of-responsibility** pipeline.  Each filter
receives an observation ``dict``, modifies one or more keys in-place (on a
copy), and returns the result.

Design contract:

* :meth:`reset` is called at the start of every episode, injecting a fresh
  independent :class:`numpy.random.Generator`.
* :meth:`apply` must *not* mutate the input dict; it must return a new dict
  (shallow copy with modified values is acceptable).
* The optional ``state`` argument allows motion-aware filters (e.g. LiDAR
  motion distortion) to access vehicle kinematics without breaking the
  uniform interface.
"""

from abc import ABC, abstractmethod

import numpy as np

from drivelab.types import AgentState


class BaseNoiseFilter(ABC):
    """Abstract base for all sensor noise filters.

    Every concrete noise filter must implement :meth:`reset` and :meth:`apply`.
    """

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> None:
        """Reset the filter state with a fresh random generator.

        Called once at the beginning of each episode to ensure reproducibility
        under ``VecEnv`` and fixed-seed evaluation.

        Args:
            rng: Independent random number generator for this filter instance.
        """

    @abstractmethod
    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Apply the noise filter to an observation dictionary.

        Args:
            obs:   Raw (or previously filtered) observation dictionary.
                   Must not be mutated; return a (shallow) copy with changes.
            state: Current :class:`~drivelab.types.AgentState`, used by
                   motion-aware filters.  May be ``None`` for filters that
                   do not require vehicle kinematics.

        Returns:
            Modified observation dictionary with noise applied.
        """
