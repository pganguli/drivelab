"""EDT-based depth sensor — lightweight camera proxy.

A physically realistic camera requires a 3-D renderer (MuJoCo offscreen).
This sensor approximates a top-down depth image by sampling the precomputed
Euclidean Distance Transform (EDT) in a rectangular window centred on the
vehicle and rotated to its heading.
"""

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np
from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]

from drivelab.sensors.base import BaseSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState


class DepthSensor(BaseSensor):
    """Top-down depth image via EDT affine warp.

    Samples the EDT array in a ``width_px x height_px`` window centred on
    the vehicle, rotated to its heading, and expressed in metres.  Not
    physically realistic — intended as a lightweight camera proxy.

    Args:
        width_px:       Output image width in pixels (default ``64``).
        height_px:      Output image height in pixels (default ``64``).
        fov_m:          Side length of the square sampling window in metres
                        (default ``10.0``).
        noise_pipeline: Ordered noise filters (default empty = perfect).

    Raises:
        ValueError: If ``width_px``, ``height_px``, or ``fov_m`` are not positive.
    """

    name = "depth"

    def __init__(
        self,
        width_px: int = 64,
        height_px: int = 64,
        fov_m: float = 10.0,
        noise_pipeline: list | None = None,
    ) -> None:
        """Initialise depth sensor."""
        super().__init__(noise_pipeline)
        if width_px < 1:
            raise ValueError(f"width_px must be at least 1, got {width_px}")
        if height_px < 1:
            raise ValueError(f"height_px must be at least 1, got {height_px}")
        if fov_m <= 0:
            raise ValueError(f"fov_m must be positive, got {fov_m}")
        self.width_px = width_px
        self.height_px = height_px
        self.fov_m = fov_m

    @property
    def observation_space(self) -> gym.spaces.Box:
        """Return Box space of shape ``(height_px, width_px)`` in metres.

        Returns:
            :class:`gymnasium.spaces.Box` with non-negative float32 values.
        """
        return gym.spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(self.height_px, self.width_px),
            dtype=np.float32,
        )

    def _to_array(self, obs: dict) -> np.ndarray:
        """Extract the ``"depth"`` array from the observation dict.

        Args:
            obs: Dict with key ``"depth"``.

        Returns:
            Shape ``(height_px, width_px)`` float32 array.
        """
        return obs["depth"]

    def observe_perfect(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Sample EDT in a vehicle-centred, heading-aligned window.

        Constructs a grid of sample points in the vehicle body frame, rotates
        them to world frame, converts to pixel space, and uses bilinear
        interpolation (``scipy.ndimage.map_coordinates``) to sample the EDT.

        Args:
            state: Agent state providing position and heading.
            world: World state providing the EDT array and map metadata.

        Returns:
            ``{"depth": ndarray(height_px, width_px)}`` in metres, float32.
        """
        edt = world.world_map.edt
        res = world.world_map.resolution
        origin = world.world_map.origin
        h, _w = edt.shape

        # Build grid of sample points in body frame (x forward, y left)
        half_fov = self.fov_m / 2.0
        xs = np.linspace(-half_fov, half_fov, self.width_px)
        ys = np.linspace(-half_fov, half_fov, self.height_px)
        grid_x, grid_y = np.meshgrid(xs, ys)  # both (H, W)

        # Rotate body-frame grid to world frame
        cos_t = np.cos(state.theta)
        sin_t = np.sin(state.theta)
        world_x = state.x + cos_t * grid_x - sin_t * grid_y
        world_y = state.y + sin_t * grid_x + cos_t * grid_y

        # Convert world coords to pixel (float) coordinates for interpolation
        px_col = (world_x - origin[0]) / res
        px_row = (h - 1) - (world_y - origin[1]) / res

        # Bilinear interpolation of EDT; out-of-bounds → 0 (outside map)
        coords = np.array([px_row.ravel(), px_col.ravel()])
        sampled = map_coordinates(
            edt,
            coords,
            order=1,
            mode="constant",
            cval=0.0,
        )
        depth_img = sampled.reshape(self.height_px, self.width_px).astype(np.float32)
        return {"depth": depth_img}
