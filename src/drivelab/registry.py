"""Platform registry and :func:`make_env` factory.

Use ``@register_platform("name")`` to register a platform class, then call
:func:`make_env` to instantiate an environment from a platform name or a
YAML config path.

Built-in platforms (CommonRoad vehicle parameter sets):

    ``"vehicle1"``  Ford Escort
    ``"vehicle2"``  BMW 320i      ← default for ``make_env``
    ``"vehicle3"``  VW Vanagon

Example::

    env = make_env("vehicle2", map_path="maps/Spa/Spa_map.yaml")
    env = make_env("vehicle2", config="configs/time_trial.yaml")
"""

from typing import Callable

from drivelab.world.png_yaml_map import PNGYAMLMap

# Global registry: platform name -> platform class
_REGISTRY: dict[str, type] = {}


def register_platform(name: str) -> Callable:
    """Class decorator that registers a platform under ``name``.

    Args:
        name: Unique platform identifier (e.g. ``"vehicle2"``).

    Returns:
        A decorator that registers the decorated class and returns it unchanged.

    Raises:
        ValueError: If ``name`` is already registered.
    """
    def decorator(cls: type) -> type:
        if name in _REGISTRY:
            raise ValueError(
                f"Platform '{name}' is already registered. "
                "Use a unique name or unregister the existing entry first."
            )
        _REGISTRY[name] = cls
        return cls
    return decorator


def list_platforms() -> list[str]:
    """Return the names of all registered platforms.

    Returns:
        Sorted list of platform name strings.
    """
    return sorted(_REGISTRY.keys())


def make_env(
    platform_or_config: str,
    map_path: str | None = None,
    config: str | None = None,
    render_mode: str | None = None,
    **kwargs,
):
    """Create an environment from a platform name or YAML config.

    Dispatch logic:

    1. If ``config`` is provided, delegates to
       :func:`~drivelab.utils.config.build_env_from_config`.
    2. If ``platform_or_config`` ends with ``.yaml``, treats it as a config path.
    3. Otherwise looks up the registered platform and calls its ``make_env`` method.

    Args:
        platform_or_config: Registered platform name or path to a ``.yaml`` config.
        map_path:           Path to a map YAML (required for platform-based creation).
        config:             Path to a full environment config YAML.
        render_mode:        ``"online"``, ``"offline"``, or ``None``.
        **kwargs:           Forwarded to the platform factory.

    Returns:
        A configured :class:`~drivelab.envs.base_env.ModularEnv`.

    Raises:
        ValueError:        If the platform is not registered and no config is given.
        FileNotFoundError: If a required file path does not exist.
    """
    from drivelab.utils.config import build_env_from_config

    # Path-based config
    if config is not None:
        return build_env_from_config(config, render_mode=render_mode)
    if platform_or_config.endswith(".yaml"):
        return build_env_from_config(platform_or_config, render_mode=render_mode)

    # Platform-based creation
    name = platform_or_config
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown platform '{name}'. "
            f"Registered platforms: {list_platforms()}. "
            "Pass config=<path> to load directly from a YAML file."
        )

    if map_path is None:
        raise ValueError(
            "map_path is required when creating a platform-based environment. "
            "Pass map_path=<path_to_map.yaml>."
        )

    world_map = PNGYAMLMap()
    world_map.load(map_path)

    platform_cls = _REGISTRY[name]
    if hasattr(platform_cls, "make_env"):
        return platform_cls.make_env(
            world_map=world_map,
            render_mode=render_mode,
            **kwargs,
        )

    raise ValueError(
        f"Platform '{name}' does not implement a make_env() class method."
    )


# ---------------------------------------------------------------------------
# Built-in platform registrations (CommonRoad vehicle parameter sets)
# ---------------------------------------------------------------------------

def _make_cr_env(vehicle_id: int, world_map, render_mode, **kwargs):
    """Shared factory for all CommonRoad-backed platforms."""
    import datetime
    import logging

    from drivelab.collision.edt_sat import EDTSATCollisionDetector
    from drivelab.envs.base_env import ModularEnv
    from drivelab.plant.single_track_drift import SingleTrackDriftPlant
    from drivelab.rendering.null_renderer import NullRenderer
    from drivelab.reward.base import CompositeReward
    from drivelab.reward.clearance import ClearanceReward
    from drivelab.reward.collision_penalty import CollisionPenaltyReward
    from drivelab.reward.cross_track_error import CrossTrackErrorReward
    from drivelab.reward.progress import ProgressReward
    from drivelab.sensors.base import SensorSuite
    from drivelab.sensors.imu import IMUSensor
    from drivelab.sensors.lidar import LidarSensor
    from vehiclemodels.parameters_vehicle1 import parameters_vehicle1
    from vehiclemodels.parameters_vehicle2 import parameters_vehicle2
    from vehiclemodels.parameters_vehicle3 import parameters_vehicle3

    _param_loaders = {1: parameters_vehicle1, 2: parameters_vehicle2, 3: parameters_vehicle3}
    p = _param_loaders[vehicle_id]()

    plant = SingleTrackDriftPlant(vehicle_id=vehicle_id)

    lidar = LidarSensor(num_beams=kwargs.pop("num_lidar_beams", 1080))
    sensors = SensorSuite([lidar, IMUSensor()])

    # Bounding box from CommonRoad vehicle dimensions
    half_l = p.l / 2.0
    half_w = p.w / 2.0
    collision = EDTSATCollisionDetector(half_l=half_l, half_w=half_w)

    reward = CompositeReward([
        (ProgressReward(scale=1.0), 1.0),
        (CrossTrackErrorReward(scale=1.0), 0.5),
        (ClearanceReward(scale=1.0, min_clearance=0.5), 0.2),
        (CollisionPenaltyReward(scale=1.0), 5.0),
    ])

    lidar_fov = float(lidar.angles[-1] - lidar.angles[0])
    renderer_override = kwargs.pop("renderer", None)
    recording_path = kwargs.pop("recording_path", None)
    if renderer_override is None:
        if render_mode == "online":
            from drivelab.rendering.rerun_renderer import RerunRenderer
            renderer = RerunRenderer(
                car_half_l=half_l, car_half_w=half_w, lidar_fov=lidar_fov,
            )
        elif render_mode == "offline":
            from drivelab.rendering.rerun_renderer import RerunRenderer
            path = recording_path or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S.rrd")
            renderer = RerunRenderer(
                recording_path=path, car_half_l=half_l, car_half_w=half_w, lidar_fov=lidar_fov,
            )
            logging.getLogger(__name__).info("Recording to: %s", path)
        else:
            renderer = NullRenderer()
    else:
        renderer = renderer_override

    return ModularEnv(
        plant=plant,
        sensors=sensors,
        world_map=world_map,
        reward=reward,
        collision=collision,
        renderer=renderer,
        waypoint_provider=kwargs.pop("waypoint_provider", None),
        dt=float(kwargs.pop("dt", 0.01)),
        max_steps=int(kwargs.pop("max_steps", 3000)),
        render_mode=render_mode,
        sensor_every_n=int(kwargs.pop("sensor_every_n", 1)),
    )


@register_platform("vehicle1")
class Vehicle1Platform:
    """Ford Escort platform (CommonRoad vehicle_id=1)."""

    @staticmethod
    def make_env(world_map, render_mode: str | None = None, **kwargs):
        return _make_cr_env(1, world_map, render_mode, **kwargs)


@register_platform("vehicle2")
class Vehicle2Platform:
    """BMW 320i platform (CommonRoad vehicle_id=2)."""

    @staticmethod
    def make_env(world_map, render_mode: str | None = None, **kwargs):
        return _make_cr_env(2, world_map, render_mode, **kwargs)


@register_platform("vehicle3")
class Vehicle3Platform:
    """VW Vanagon platform (CommonRoad vehicle_id=3)."""

    @staticmethod
    def make_env(world_map, render_mode: str | None = None, **kwargs):
        return _make_cr_env(3, world_map, render_mode, **kwargs)
