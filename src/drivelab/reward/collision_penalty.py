"""Collision penalty reward.

Applies a one-shot negative reward whenever a collision is detected, to
strongly discourage unsafe behaviour.
"""

import numpy as np

from drivelab.reward.base import BaseReward


class CollisionPenaltyReward(BaseReward):
    """Fixed negative reward on collision.

    ``reward = -scale`` if ``info["collision"]`` is ``True``, else ``0.0``.

    Args:
        scale: Magnitude of the collision penalty (default ``5.0``).
               Must be positive.

    Raises:
        ValueError: If ``scale`` is not positive.
    """

    def __init__(self, scale: float = 5.0) -> None:
        """Initialise with penalty magnitude."""
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.scale = scale

    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Return ``-scale`` if colliding, else ``0.0``.

        Args:
            _obs:     Previous observation (unused).
            _action:  Action taken (unused).
            _next_obs: Next observation (unused).
            info:     Step info dict; must contain ``"collision"`` key.

        Returns:
            Non-positive collision penalty.
        """
        if info.get("collision", False):
            return float(-self.scale)
        return 0.0
