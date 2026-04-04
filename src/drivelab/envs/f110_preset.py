"""F1Tenth defaults factory.

Provides :func:`make_f110_env` as a convenience wrapper that builds a
:class:`~drivelab.envs.base_env.ModularEnv` with F1Tenth defaults without
requiring a full YAML config file.
"""

import datetime
import logging

from drivelab.collision.edt_sat import EDTSATCollisionDetector
from drivelab.envs.base_env import ModularEnv
from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
from drivelab.rendering.base import BaseRenderer
from drivelab.rendering.null_renderer import NullRenderer
from drivelab.reward.base import CompositeReward
from drivelab.reward.clearance import ClearanceReward
from drivelab.reward.collision_penalty import CollisionPenaltyReward
from drivelab.reward.cross_track_error import CrossTrackErrorReward
from drivelab.reward.progress import ProgressReward
from drivelab.sensors.base import SensorSuite
from drivelab.sensors.imu import IMUSensor
from drivelab.sensors.lidar import LidarSensor
from drivelab.utils.config import load_vehicle_params

# F1Tenth bounding box (Traxxas Slash 1:10 car)
_F1TENTH_HALF_L = 0.29    # m (58 cm wheelbase / 2)
_F1TENTH_HALF_W = 0.155   # m (31 cm width / 2)


def make_f110_env(
    world_map,
    render_mode: str | None = None,
    waypoint_provider=None,
    num_lidar_beams: int = 1080,
    renderer: BaseRenderer | None = None,
    recording_path: str | None = None,
    dt: float = 0.01,
    max_steps: int = 3000,
    sensor_every_n: int = 1,
) -> ModularEnv:
    """Build a :class:`~drivelab.envs.base_env.ModularEnv` with F1Tenth defaults.

    Uses:

    * :class:`~drivelab.plant.dynamic_bicycle_pacejka.DynamicBicyclePacejka`
    * 1080-beam ``LidarSensor`` + ``IMUSensor``
    * :class:`~drivelab.collision.edt_sat.EDTSATCollisionDetector`
    * :class:`~drivelab.reward.base.CompositeReward` (progress + CTE + clearance + penalty)

    Args:
        world_map:         Loaded :class:`~drivelab.world.base.BaseMap`.
        render_mode:       ``"online"``, ``"offline"``, or ``None`` (default ``None``).
        waypoint_provider: Optional :class:`~drivelab.utils.waypoint_utils.WaypointProvider`.
        num_lidar_beams:   Number of LiDAR beams (default ``1080``).
        renderer:          Custom renderer; overrides ``render_mode`` selection.
        dt:                Simulation timestep in seconds (default ``0.01``).
        max_steps:         Episode length in steps (default ``3000``).

    Returns:
        Configured :class:`~drivelab.envs.base_env.ModularEnv`.
    """
    params = load_vehicle_params("f1tenth")
    plant = DynamicBicyclePacejka(params=params)

    lidar = LidarSensor(num_beams=num_lidar_beams)
    sensors = SensorSuite([lidar, IMUSensor()])

    collision = EDTSATCollisionDetector(
        half_l=_F1TENTH_HALF_L,
        half_w=_F1TENTH_HALF_W,
    )

    reward = CompositeReward([
        (ProgressReward(scale=1.0), 1.0),
        (CrossTrackErrorReward(scale=1.0), 0.5),
        (ClearanceReward(scale=1.0, min_clearance=0.3), 0.2),
        (CollisionPenaltyReward(scale=1.0), 5.0),
    ])

    lidar_fov = float(lidar.angles[-1] - lidar.angles[0])
    if renderer is None:
        if render_mode == "online":
            from drivelab.rendering.rerun_renderer import RerunRenderer  # optional dep
            renderer = RerunRenderer(
                car_half_l=_F1TENTH_HALF_L,
                car_half_w=_F1TENTH_HALF_W,
                lidar_fov=lidar_fov,
            )
        elif render_mode == "offline":
            from drivelab.rendering.rerun_renderer import RerunRenderer  # optional dep
            path = recording_path or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S.rrd")
            renderer = RerunRenderer(
                recording_path=path,
                car_half_l=_F1TENTH_HALF_L,
                car_half_w=_F1TENTH_HALF_W,
                lidar_fov=lidar_fov,
            )
            logging.getLogger(__name__).info("Recording to: %s", path)
        else:
            renderer = NullRenderer()

    return ModularEnv(
        plant=plant,
        sensors=sensors,
        world_map=world_map,
        reward=reward,
        collision=collision,
        renderer=renderer,
        waypoint_provider=waypoint_provider,
        dt=dt,
        max_steps=max_steps,
        render_mode=render_mode,
        sensor_every_n=sensor_every_n,
    )
