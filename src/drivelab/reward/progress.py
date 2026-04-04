"""Progress-along-track reward.

Rewards the agent for advancing along the track centre-line.  Uses the
``delta_progress`` field from the :class:`~drivelab.types.WaypointInfo`
stored in ``info["waypoint"]``.
"""

import numpy as np

from drivelab.reward.base import BaseReward


class ProgressReward(BaseReward):
    """Reward proportional to arc-length progress along the track.

    ``reward = scale * info["waypoint"].delta_progress``

    A positive ``delta_progress`` means the agent moved forward along the track.
    Reversing yields a negative reward.

    Args:
        scale: Reward multiplier (default ``1.0``).

    Raises:
        ValueError: If ``scale`` is zero.
    """

    def __init__(self, scale: float = 1.0) -> None:
        """Initialise with scale factor."""
        if scale == 0:
            raise ValueError("scale must be non-zero.")
        self.scale = scale

    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Return ``scale * delta_progress`` from the waypoint info.

        Returns ``0.0`` if ``info["waypoint"]`` is ``None`` (no waypoints loaded).

        Args:
            _obs:     Previous observation (unused).
            _action:  Action taken (unused).
            _next_obs: Next observation (unused).
            info:     Step info dict; must contain ``"waypoint"`` key.

        Returns:
            Scalar progress reward.
        """
        wp = info.get("waypoint")
        if wp is None:
            return 0.0
        return float(self.scale * wp.delta_progress)
