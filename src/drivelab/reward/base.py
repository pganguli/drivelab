"""Abstract base class and composite aggregator for reward functions.

Reward functions follow a simple functional interface: :meth:`compute` takes
the previous observation, the action taken, the next observation, and the
info dict returned by :meth:`~drivelab.envs.base_env.ModularEnv.step`, and
returns a scalar reward.

The :class:`CompositeReward` aggregates multiple reward terms with per-term
scale factors.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseReward(ABC):
    """Abstract base class for scalar reward functions.

    All reward functions must implement :meth:`compute` and may optionally
    override :meth:`on_reset` for stateful initialisation.
    """

    def on_reset(self, obs: dict, info: dict) -> None:  # noqa: B027
        """Hook called at the start of a new episode.

        Use this to reset any internal state (e.g. previous progress) that
        depends on the initial observation or info dict.

        Args:
            obs:  Initial observation returned by
                  :meth:`~drivelab.envs.base_env.ModularEnv.reset`.
            info: Initial info dict.
        """

    @abstractmethod
    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Compute the scalar reward for one transition.

        Args:
            obs:      Observation before the action was applied.
            action:   Action taken by the agent.
            next_obs: Observation after the action was applied.
            info:     Info dict from :meth:`~drivelab.envs.base_env.ModularEnv.step`,
                      which includes ``"waypoint"``, ``"clearance"``, and ``"collision"`` keys.

        Returns:
            Scalar reward value.
        """


class CompositeReward(BaseReward):
    """Weighted sum of multiple :class:`BaseReward` components.

    Args:
        components: List of ``(reward_fn, scale)`` tuples.  The total reward
                    is ``sum(scale_i * reward_i.compute(...))``.

    Raises:
        ValueError: If ``components`` is empty.
    """

    def __init__(self, components: list) -> None:
        """Initialise with a list of (BaseReward, float) tuples."""
        if not components:
            raise ValueError("CompositeReward requires at least one component.")
        for i, item in enumerate(components):
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                raise ValueError(
                    f"Component {i} must be a (BaseReward, float) tuple, got {type(item)}"
                )
            reward_fn, scale = item
            if not isinstance(reward_fn, BaseReward):
                raise TypeError(
                    f"Component {i}: first element must be a BaseReward, "
                    f"got {type(reward_fn)}"
                )
            if not isinstance(scale, (int, float)):
                raise TypeError(
                    f"Component {i}: scale must be a number, got {type(scale)}"
                )
        self._components: list = list(components)

    def on_reset(self, obs: dict, info: dict) -> None:
        """Forward :meth:`on_reset` to all component reward functions.

        Args:
            obs:  Initial observation.
            info: Initial info dict.
        """
        for reward_fn, _ in self._components:
            reward_fn.on_reset(obs, info)

    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Return the weighted sum of all component rewards.

        Args:
            obs:      Previous observation.
            action:   Action taken.
            next_obs: Next observation.
            info:     Step info dict.

        Returns:
            Weighted scalar reward.
        """
        total = 0.0
        for reward_fn, scale in self._components:
            total += scale * reward_fn.compute(obs, action, next_obs, info)
        return float(total)
