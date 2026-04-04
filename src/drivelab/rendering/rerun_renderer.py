"""RerunRenderer — live visualisation and offline recording.

Uses `Rerun <https://www.rerun.io/>`_ (``pip install rerun-sdk``) as the
primary renderer.  Supports:

* Live viewer (spawned automatically when no ``recording_path`` is provided).
* Offline ``.rrd`` recording for replay and frame export::

      rerun run.rrd --save-screenshot frames/

Rerun is a required dependency for ``render_mode="online"`` or ``"offline"``.
Import of this module raises :class:`ImportError` if ``rerun-sdk`` is not installed.
"""

try:
    import rerun as rr  # type: ignore[import-untyped]
except ImportError as _exc:
    raise ImportError(
        "rerun-sdk is required for RerunRenderer. Install with: pip install rerun-sdk"
    ) from _exc

import numpy as np

from drivelab.rendering.base import BaseRenderer, EnvState, lidar_to_xy

# Render colors (RGB).
_COLOR_CAR_OUTLINE = [255, 80, 0]    # orange
_COLOR_HEADING_TRAIL = [255, 200, 0]  # yellow
_COLOR_LIDAR = [0, 200, 255]          # cyan


def _corner(
    lx: float, ly: float, col: float, row: float, cos_t: float, sin_t: float
) -> list[float]:
    """Rotate a local-frame bounding-box offset into pixel-space coordinates."""
    return [col + lx * cos_t - ly * sin_t, row - (lx * sin_t + ly * cos_t)]


class RerunRenderer(BaseRenderer):
    """Renders the simulation to a Rerun viewer or ``.rrd`` recording file.

    All 2-D geometry (agent arrow, LiDAR, trajectory) is logged in pixel
    coordinates so it overlays directly on the map image without needing
    Rerun transform primitives.

    Args:
        recording_path: If provided, frames are saved to this ``.rrd`` file
                        instead of spawning a live viewer.

    Example::

        renderer = RerunRenderer()                      # live viewer
        renderer = RerunRenderer("run.rrd")             # offline recording
    """

    def __init__(
        self,
        recording_path: str | None = None,
        car_half_l: float = 0.29,
        car_half_w: float = 0.155,
        lidar_fov: float = 4.7,
    ) -> None:
        """Initialise Rerun and optionally open a recording file.

        Args:
            recording_path: If provided, frames are saved to this ``.rrd`` file
                            instead of spawning a live viewer.
            car_half_l:     Half-length of the car bounding box in metres.
            car_half_w:     Half-width of the car bounding box in metres.
            lidar_fov:      LiDAR field of view in radians — must match the
                            :class:`~drivelab.sensors.lidar.LidarSensor` configured
                            for this environment.
        """
        rr.init("drivelab", spawn=(recording_path is None))
        if recording_path is not None:
            rr.save(recording_path)
        self._recording_path = recording_path
        self._car_half_l = car_half_l
        self._car_half_w = car_half_w
        self._lidar_half_fov = lidar_fov / 2.0
        # Per-agent trajectory history as pixel (col, row) positions
        self._trajectories: list[list[list[float]]] = []
        # Map is static — logged once outside the timeline so it's always visible
        self._map_logged: bool = False

        # Send a blueprint so all world entities share one 2D view by default
        blueprint = rr.blueprint.Blueprint(
            rr.blueprint.Spatial2DView(
                name="world",
                origin="/",
                contents=["world/**"],
            ),
            collapse_panels=True,
        )
        rr.send_blueprint(blueprint)

    def render(self, env_state: EnvState) -> None:
        """Log the current environment state to Rerun.

        Logs:

        * ``world/map``             — occupancy grid as RGB image.
        * ``world/agent_{i}``       — heading arrow in pixel space.
        * ``world/agent_{i}/lidar`` — LiDAR point cloud in pixel space.
        * ``world/agent_{i}/trail`` — trajectory line strip in pixel space.
        * ``metrics/reward``        — scalar reward.
        * ``metrics/speed``         — ego speed.
        * ``metrics/clearance``     — ego clearance.

        Args:
            env_state: Current environment snapshot.
        """
        if not self._map_logged:
            rr.log("world/map", rr.Image(env_state.world_map.as_rgb()), static=True)
            self._map_logged = True
        rr.set_time("step", sequence=env_state.step)

        wmap = env_state.world_map
        res = wmap.resolution
        h = wmap.occupancy.shape[0]

        while len(self._trajectories) < len(env_state.agent_states):
            self._trajectories.append([])

        for i, agent in enumerate(env_state.agent_states):
            entity = f"world/agent_{i}"

            # World → pixel: col increases east, row increases south (- world-y)
            col = (agent.x - wmap.origin[0]) / res
            row = h - 1 - (agent.y - wmap.origin[1]) / res

            # --- car outline: rotated rectangle in pixel space ---------------
            # Local-frame corners: (±half_l, ±half_w), wound so the strip closes
            hl, hw = self._car_half_l / res, self._car_half_w / res
            cos_t, sin_t = np.cos(agent.theta), np.sin(agent.theta)

            corners = [
                _corner( hl,  hw, col, row, cos_t, sin_t),  # front-right
                _corner( hl, -hw, col, row, cos_t, sin_t),  # front-left
                _corner(-hl, -hw, col, row, cos_t, sin_t),  # rear-left
                _corner(-hl,  hw, col, row, cos_t, sin_t),  # rear-right
                _corner( hl,  hw, col, row, cos_t, sin_t),  # close the rectangle
            ]
            rr.log(
                f"{entity}/outline",
                rr.LineStrips2D([corners], colors=[_COLOR_CAR_OUTLINE]),
            )

            # --- heading arrow inside the car --------------------------------
            arrow_col = cos_t * hl
            arrow_row = -sin_t * hl
            rr.log(
                f"{entity}/heading",
                rr.Arrows2D(
                    origins=[[col, row]],
                    vectors=[[arrow_col, arrow_row]],
                    colors=[_COLOR_HEADING_TRAIL],
                ),
            )

            # Accumulate and draw trajectory trail
            self._trajectories[i].append([col, row])
            if len(self._trajectories[i]) >= 2:
                rr.log(
                    f"{entity}/trail",
                    rr.LineStrips2D(
                        [self._trajectories[i]],
                        colors=[_COLOR_HEADING_TRAIL],
                    ),
                )

            # LiDAR point cloud — convert world points to pixel space
            if i < len(env_state.observations):
                ranges = env_state.observations[i].get("lidar")
                if ranges is not None:
                    n_beams = len(ranges)
                    angles = np.linspace(-self._lidar_half_fov, self._lidar_half_fov, n_beams)
                    world_pts = lidar_to_xy(ranges, agent, angles)
                    px_cols = (world_pts[:, 0] - wmap.origin[0]) / res
                    px_rows = h - 1 - (world_pts[:, 1] - wmap.origin[1]) / res
                    rr.log(
                        f"{entity}/lidar",
                        rr.Points2D(
                            np.stack([px_cols, px_rows], axis=-1),
                            colors=_COLOR_LIDAR,
                        ),
                    )

        rr.log("metrics/reward", rr.Scalars(env_state.last_reward))
        if env_state.agent_states:
            rr.log("metrics/speed", rr.Scalars(env_state.agent_states[0].speed))
        rr.log("metrics/clearance", rr.Scalars(env_state.clearance))

    def close(self) -> None:
        """Flush any pending Rerun data.  (Rerun cleans up on process exit.)"""
        self._trajectories.clear()
        self._map_logged = False
