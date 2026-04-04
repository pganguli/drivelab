"""Speed-tracking reward.

Rewards or penalises the agent for deviating from a reference speed, either
a fixed scalar or the per-waypoint ``v_ref`` column from the waypoints CSV.
"""

import numpy as np

from drivelab.reward.base import BaseReward


class SpeedTrackingReward(BaseReward):
    """Negative quadratic penalty on speed error relative to a reference.

    ``reward = -scale * (speed - v_ref)²``

    If ``info["waypoint"]`` is available and the waypoints have a ``"v_ref"``
    column, the reference speed is taken from the nearest waypoint.
    Otherwise :attr:`default_v_ref` is used.

    Args:
        default_v_ref: Reference speed in m/s (used when no waypoint v_ref
                       is available).
        scale:         Penalty multiplier (default ``1.0``).  Must be positive.
        obs_speed_key: Key in the observation dict that contains the agent
                       speed.  If ``None``, the speed is read directly from
                       ``info["speed"]`` (must be populated by the environment).

    Raises:
        ValueError: If ``default_v_ref`` is negative or ``scale`` is not positive.
    """

    def __init__(
        self,
        default_v_ref: float = 5.0,
        scale: float = 1.0,
        obs_speed_key: str | None = None,
    ) -> None:
        """Initialise speed-tracking reward."""
        if default_v_ref < 0:
            raise ValueError(
                f"default_v_ref must be non-negative, got {default_v_ref}"
            )
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.default_v_ref = default_v_ref
        self.scale = scale
        self.obs_speed_key = obs_speed_key

    def compute(
        self,
        obs: dict,
        action: np.ndarray,
        next_obs: dict,
        info: dict,
    ) -> float:
        """Return ``-scale * (speed - v_ref)²``.

        Args:
            _obs:     Previous observation (unused).
            _action:  Action taken (unused).
            next_obs: Next observation.  If :attr:`obs_speed_key` is set,
                      speed is read from ``next_obs[obs_speed_key]``.
            info:     Step info dict.

        Returns:
            Non-positive speed-tracking penalty.
        """
        # Resolve current speed
        if self.obs_speed_key and self.obs_speed_key in next_obs:
            speed = float(next_obs[self.obs_speed_key])
        else:
            speed = float(info.get("speed", 0.0))

        # Resolve reference speed
        wp = info.get("waypoint")
        if wp is not None and hasattr(wp, "v_ref"):
            v_ref = float(wp.v_ref)
        else:
            v_ref = self.default_v_ref

        return float(-self.scale * (speed - v_ref) ** 2)
