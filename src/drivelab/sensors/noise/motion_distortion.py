"""LiDAR motion distortion noise filter.

During a LiDAR scan, the vehicle moves between the first and last beam
acquisition.  This filter shifts each range beam by an amount proportional to
the vehicle velocity and the beam's angular position in the scan, simulating
the distorted point cloud a real rotating LiDAR would produce.
"""

import numpy as np

from drivelab.sensors.noise.base import BaseNoiseFilter
from drivelab.types import AgentState


class MotionDistortion(BaseNoiseFilter):
    """LiDAR motion distortion based on vehicle velocity.

    Each beam is acquired at a different instant during the scan.  The vehicle
    translation between the first beam (``t=0``) and beam ``i`` (``t = i / N * T``)
    is applied as a lateral range shift in the beam direction.

    Args:
        scan_period: Total scan duration in seconds (``1 / scan_rate_hz``).
        ranges_key:  Observation dict key containing the range array
                     (default ``"ranges"``).
        angles_key:  Observation dict key containing the angle array
                     (default ``"angles"``).  If ``None``, angles are assumed
                     to be uniformly spaced and derived from the range length
                     with :attr:`fov`.
        fov:         Field of view in radians, used when ``angles_key`` is
                     ``None`` (default ``4.71239`` ≈ 270°).

    Raises:
        ValueError: If ``scan_period`` is non-positive.
    """

    def __init__(
        self,
        scan_period: float,
        ranges_key: str = "ranges",
        angles_key: str | None = None,
        fov: float = 4.71239,
    ) -> None:
        """Initialise motion distortion filter."""
        if scan_period <= 0:
            raise ValueError(f"scan_period must be positive, got {scan_period}")
        self.scan_period = scan_period
        self.ranges_key = ranges_key
        self.angles_key = angles_key
        self.fov = fov

    def reset(self, rng: np.random.Generator) -> None:
        """No-op; motion distortion is deterministic given state.

        Args:
            rng: Unused.
        """
        _ = rng  # intentionally unused — deterministic given state

    def apply(
        self,
        obs: dict,
        state: AgentState | None = None,
    ) -> dict:
        """Apply motion distortion to the LiDAR range array.

        The range for beam ``i`` is shifted by the component of the vehicle's
        displacement over ``t_i = i/N * scan_period`` along the beam direction.

        If ``state`` is ``None``, the filter is a no-op.

        Args:
            obs:   Observation dict containing the ranges array.
            state: Current agent state providing ``vx``, ``vy``, and ``theta``.

        Returns:
            Shallow-copied dict with motion-distorted ranges.

        Raises:
            KeyError: If :attr:`ranges_key` is not present in ``obs``.
        """
        if self.ranges_key not in obs:
            raise KeyError(
                f"Key '{self.ranges_key}' not found in observation dict. "
                f"Available keys: {list(obs.keys())}"
            )
        if state is None:
            return obs  # no distortion without kinematic info

        ranges = np.asarray(obs[self.ranges_key], dtype=np.float64)
        n_beams = len(ranges)

        if self.angles_key and self.angles_key in obs:
            angles = np.asarray(obs[self.angles_key], dtype=np.float64) + state.theta
        else:
            angles = state.theta + np.linspace(-self.fov / 2, self.fov / 2, n_beams)

        # Time fraction for each beam
        t_frac = np.linspace(0.0, 1.0, n_beams) * self.scan_period

        # Vehicle displacement at each beam time in world frame
        dx_world = state.vx * np.cos(state.theta) - state.vy * np.sin(state.theta)
        dy_world = state.vx * np.sin(state.theta) + state.vy * np.cos(state.theta)

        # Projection of displacement onto each beam direction
        beam_x = np.cos(angles)
        beam_y = np.sin(angles)
        displacement_proj = (dx_world * beam_x + dy_world * beam_y) * t_frac

        result = dict(obs)
        result[self.ranges_key] = ranges - displacement_proj  # subtract vehicle motion
        return result
