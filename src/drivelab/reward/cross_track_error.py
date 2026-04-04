"""Cross-track error (CTE) penalty reward.

Penalises lateral deviation from the track centre-line.  Uses the signed
``cte`` field from :class:`~drivelab.types.WaypointInfo` in ``info["waypoint"]``.
"""

import numpy as np

from drivelab.reward.base import BaseReward


class CrossTrackErrorReward(BaseReward):
    """Negative quadratic penalty on cross-track error.

    ``reward = -scale * cte²``

    Smaller CTE (closer to centreline) produces a less-negative (higher) reward.

    Args:
        scale: Penalty multiplier (default ``1.0``).  Must be positive.

    Raises:
        ValueError: If ``scale`` is not positive.
    """

    def __init__(self, scale: float = 1.0) -> None:
        """Initialise with scale factor."""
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
        """Return ``-scale * cte²``.

        Returns ``0.0`` if ``info["waypoint"]`` is ``None``.

        Args:
            _obs:     Previous observation (unused).
            _action:  Action taken (unused).
            _next_obs: Next observation (unused).
            info:     Step info dict; must contain ``"waypoint"`` key.

        Returns:
            Non-positive CTE penalty.
        """
        wp = info.get("waypoint")
        if wp is None:
            return 0.0
        return float(-self.scale * wp.cte ** 2)
