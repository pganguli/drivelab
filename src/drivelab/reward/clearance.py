"""Clearance-based proximity penalty.

Penalises the agent for being too close to walls.  Uses the precomputed EDT
clearance from ``info["clearance"]`` — no additional computation beyond what
the collision detector already provides.
"""

import numpy as np

from drivelab.reward.base import BaseReward


class ClearanceReward(BaseReward):
    """Penalty that activates when wall clearance drops below a threshold.

    ``reward = scale * min(0, clearance - min_clearance)``

    Zero reward when sufficiently clear; linearly increasing penalty as the
    vehicle approaches the wall.

    Args:
        scale:         Penalty multiplier (default ``1.0``).  Must be positive.
        min_clearance: Clearance threshold in metres (default ``0.2``).

    Raises:
        ValueError: If ``scale`` or ``min_clearance`` are not positive.
    """

    def __init__(self, scale: float = 1.0, min_clearance: float = 0.2) -> None:
        """Initialise with scale and minimum clearance threshold."""
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if min_clearance <= 0:
            raise ValueError(f"min_clearance must be positive, got {min_clearance}")
        self.scale = scale
        self.min_clearance = min_clearance

    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Return ``scale * min(0, clearance - min_clearance)``.

        Args:
            _obs:     Previous observation (unused).
            _action:  Action taken (unused).
            _next_obs: Next observation (unused).
            info:     Step info dict; must contain ``"clearance"`` key.

        Returns:
            Non-positive clearance penalty.
        """
        clearance = float(info.get("clearance", 0.0))
        return float(self.scale * min(0.0, clearance - self.min_clearance))
