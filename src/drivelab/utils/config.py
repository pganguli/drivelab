"""YAML configuration loader and environment factory.

Loads vehicle parameters and full environment configurations from YAML files.
:func:`build_env_from_config` is the high-level entry point that constructs a
complete :class:`~drivelab.envs.base_env.ModularEnv` from a single YAML file.
"""

import os

import yaml

from drivelab.types import VehicleParams

# Path to bundled vehicle-parameter YAML files
_PARAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "plant", "vehicle_params")


def load_vehicle_params(source: str) -> VehicleParams:
    """Load a :class:`~drivelab.types.VehicleParams` from a YAML file.

    ``source`` can be:

    * An absolute or relative file path ending in ``.yaml``.
    * A short name like ``"f1tenth"`` — resolved to the bundled YAML at
      ``plant/vehicle_params/f1tenth.yaml``.

    Args:
        source: File path or short name.

    Returns:
        Populated :class:`~drivelab.types.VehicleParams` instance.

    Raises:
        FileNotFoundError: If the YAML file cannot be found.
        ValueError:        If required keys are missing.
    """
    path = _resolve_params_path(source)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    required = {
        "m",
        "iz",
        "h_cg",
        "lf",
        "lr",
        "b",
        "c",
        "d",
        "max_steer",
        "max_accel",
        "max_decel",
        "wheel_radius",
    }
    missing = required - set(raw.keys())
    if missing:
        raise ValueError(
            f"Vehicle params YAML '{path}' is missing required keys: {sorted(missing)}"
        )

    return VehicleParams(
        m=float(raw["m"]),
        iz=float(raw["iz"]),
        h_cg=float(raw["h_cg"]),
        lf=float(raw["lf"]),
        lr=float(raw["lr"]),
        b=float(raw["b"]),
        c=float(raw["c"]),
        d=float(raw["d"]),
        max_steer=float(raw["max_steer"]),
        max_accel=float(raw["max_accel"]),
        max_decel=float(raw["max_decel"]),
        wheel_radius=float(raw["wheel_radius"]),
        drag_coeff=float(raw.get("drag_coeff", 0.0)),
        dt_steer=float(raw.get("dt_steer", 0.1)),
    )


def _resolve_params_path(source: str) -> str:
    """Resolve a vehicle-params source string to an absolute file path.

    Args:
        source: File path or short name (e.g. ``"f1tenth"``).

    Returns:
        Absolute path to the YAML file.

    Raises:
        FileNotFoundError: If neither the direct path nor the bundled path exists.
    """
    if os.path.isfile(source):
        return source
    bundled = os.path.normpath(os.path.join(_PARAMS_DIR, f"{source}.yaml"))
    if os.path.isfile(bundled):
        return bundled
    raise FileNotFoundError(
        f"Vehicle params not found for '{source}'. Checked: '{source}' and '{bundled}'."
    )


def load_yaml(path: str) -> dict:
    """Load and return the contents of a YAML file as a dict.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML contents as a dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the file cannot be parsed as a dict.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at '{path}', got {type(data)}")
    return data


def build_integrator(cfg: dict):
    """Construct an integrator from a config sub-dict.

    Args:
        cfg: Dict with at least ``{"type": "..."}`` and optional keyword args.

    Returns:
        A :class:`~drivelab.plant.integrator.BaseIntegrator` instance.

    Raises:
        ValueError: If the integrator type is unknown.
    """
    from drivelab.plant.integrator import (
        RK4Integrator,
        SciPyIntegrator,
        SubstepEulerIntegrator,
    )

    itype = cfg.get("type", "scipy").lower()
    if itype == "scipy":
        return SciPyIntegrator(
            method=cfg.get("method", "RK45"),
            rtol=float(cfg.get("rtol", 1e-6)),
            atol=float(cfg.get("atol", 1e-8)),
        )
    if itype == "rk4":
        return RK4Integrator()
    if itype == "substep_euler":
        return SubstepEulerIntegrator(substeps=int(cfg.get("substeps", 10)))
    raise ValueError(
        f"Unknown integrator type '{itype}'. Valid choices: 'scipy', 'rk4', 'substep_euler'."
    )


def build_plant(cfg: dict):
    """Construct a plant from a config sub-dict.

    Args:
        cfg: Dict with ``{"type": "...", "params": "...", "integrator": {...}}``.

    Returns:
        A :class:`~drivelab.plant.base.BasePlant` instance.

    Raises:
        ValueError: If the plant type is unknown.
    """
    from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka

    ptype = cfg.get("type", "dynamic_bicycle_pacejka").lower()
    params = load_vehicle_params(cfg.get("params", "f1tenth"))

    if ptype != "dynamic_bicycle_pacejka":
        raise ValueError(
            f"Unknown plant type '{ptype}'. Valid choices: ['dynamic_bicycle_pacejka']"
        )
    return DynamicBicyclePacejka(params=params)


def build_noise_filter(cfg: dict):
    """Construct a noise filter from a config dict.

    Args:
        cfg: Dict with ``{"type": "...", ...kwargs}``.

    Returns:
        A :class:`~drivelab.sensors.noise.base.BaseNoiseFilter` instance.

    Raises:
        ValueError: If the noise type is unknown.
    """
    from drivelab.sensors.noise.bias_drift import BiasDrift
    from drivelab.sensors.noise.dropout import Dropout
    from drivelab.sensors.noise.gaussian import GaussianNoise
    from drivelab.sensors.noise.motion_distortion import MotionDistortion
    from drivelab.sensors.noise.multipath import MultipathNoise
    from drivelab.sensors.noise.quantization import QuantizationNoise

    ntype = cfg.get("type", "").lower()
    key = cfg.get("key", "")
    filter_map = {
        "gaussian": lambda: GaussianNoise(key=key, std=float(cfg["std"])),
        "bias_drift": lambda: BiasDrift(key=key, rate=float(cfg["rate"])),
        "dropout": lambda: Dropout(
            key=key,
            dropout_prob=float(cfg["prob"]),
            fill_value=float(cfg.get("fill_value", 0.0)),
        ),
        "multipath": lambda: MultipathNoise(
            key=key,
            prob=float(cfg["prob"]),
            jump_std=float(cfg["jump_std"]),
        ),
        "quantization": lambda: QuantizationNoise(
            key=key,
            step_size=float(cfg["step_size"]),
        ),
        "motion_distortion": lambda: MotionDistortion(
            scan_period=float(cfg["scan_period"]),
        ),
    }
    if ntype not in filter_map:
        raise ValueError(
            f"Unknown noise type '{ntype}'. Valid choices: {sorted(filter_map.keys())}"
        )
    return filter_map[ntype]()


def build_sensor(cfg: dict):
    """Construct a sensor from a config sub-dict.

    Args:
        cfg: Dict with ``{"type": "...", ..., "noise": [...]}``.

    Returns:
        A :class:`~drivelab.sensors.base.BaseSensor` instance.

    Raises:
        ValueError: If the sensor type is unknown.
    """
    from drivelab.sensors.depth import DepthSensor
    from drivelab.sensors.gps import GPSSensor
    from drivelab.sensors.imu import IMUSensor
    from drivelab.sensors.lidar import LidarSensor

    stype = cfg.get("type", "").lower()
    noise = [build_noise_filter(n) for n in cfg.get("noise", [])]

    if stype == "lidar":
        return LidarSensor(
            num_beams=int(cfg.get("num_beams", 1080)),
            fov=float(cfg.get("fov", 4.7)),
            max_range=float(cfg.get("max_range", 30.0)),
            noise_pipeline=noise,
        )
    if stype == "imu":
        return IMUSensor(noise_pipeline=noise)
    if stype == "gps":
        return GPSSensor(noise_pipeline=noise)
    if stype == "depth":
        return DepthSensor(
            width_px=int(cfg.get("width_px", 64)),
            height_px=int(cfg.get("height_px", 64)),
            fov_m=float(cfg.get("fov_m", 10.0)),
            noise_pipeline=noise,
        )
    raise ValueError(f"Unknown sensor type '{stype}'. Valid choices: lidar, imu, gps, depth.")


def build_reward(cfg: dict):
    """Construct a reward function from a config sub-dict.

    Args:
        cfg: Dict with ``{"type": "...", ...}``.  For composite rewards, use
             ``{"type": "composite", "components": [...]}``.  Each component's
             ``scale`` key is used as the outer weight in
             :class:`~drivelab.reward.base.CompositeReward`; individual reward
             objects are always constructed with ``scale=1.0``.

    Returns:
        A :class:`~drivelab.reward.base.BaseReward` instance.

    Raises:
        ValueError: If the reward type is unknown.
    """
    from drivelab.reward.base import CompositeReward
    from drivelab.reward.clearance import ClearanceReward
    from drivelab.reward.collision_penalty import CollisionPenaltyReward
    from drivelab.reward.cross_track_error import CrossTrackErrorReward
    from drivelab.reward.progress import ProgressReward
    from drivelab.reward.speed_tracking import SpeedTrackingReward

    rtype = cfg.get("type", "").lower()

    reward_map = {
        "progress": lambda: ProgressReward(scale=1.0),
        "cross_track_error": lambda: CrossTrackErrorReward(scale=1.0),
        "clearance": lambda: ClearanceReward(
            scale=1.0,
            min_clearance=float(cfg.get("min_clearance", 0.2)),
        ),
        "collision_penalty": lambda: CollisionPenaltyReward(scale=1.0),
        "speed_tracking": lambda: SpeedTrackingReward(
            default_v_ref=float(cfg.get("v_ref", 5.0)),
            scale=1.0,
        ),
    }

    if rtype == "composite":
        components = [
            (build_reward(c), float(c.get("scale", 1.0)))
            for c in cfg.get("components", [])
        ]
        return CompositeReward(components)

    if rtype not in reward_map:
        raise ValueError(
            f"Unknown reward type '{rtype}'. "
            f"Valid choices: {[*sorted(reward_map.keys()), 'composite']}"
        )
    return reward_map[rtype]()


def build_env_from_config(
    config_path: str,
    render_mode: str | None = None,
):
    """Build a :class:`~drivelab.envs.base_env.ModularEnv` from a YAML config file.

    Args:
        config_path:  Path to the environment config YAML.
        render_mode:  Override the render mode from the config
                      (``"human"`` or ``None``).

    Returns:
        A configured :class:`~drivelab.envs.base_env.ModularEnv`.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError:        If required config keys are missing.
    """
    from drivelab.collision.edt_sat import EDTSATCollisionDetector
    from drivelab.envs.base_env import ModularEnv
    from drivelab.rendering.null_renderer import NullRenderer
    from drivelab.rendering.rerun_renderer import RerunRenderer
    from drivelab.sensors.base import SensorSuite
    from drivelab.utils.waypoint_utils import WaypointProvider, load_waypoints
    from drivelab.world.png_yaml_map import PNGYAMLMap

    cfg = load_yaml(config_path)
    cfg_dir = os.path.dirname(config_path)

    plant = build_plant(cfg.get("plant", {}))

    sensors_cfg = cfg.get("sensors", [])
    sensors = SensorSuite([build_sensor(s) for s in sensors_cfg])

    map_path = os.path.join(cfg_dir, cfg["map"])
    world_map = PNGYAMLMap()
    world_map.load(map_path)

    waypoints = None
    wp_provider = None
    if "waypoints" in cfg:
        wp_path = os.path.join(cfg_dir, cfg["waypoints"])
        cols = cfg.get("waypoint_columns")
        waypoints = load_waypoints(wp_path, columns=cols)
        wp_provider = WaypointProvider(waypoints)

    reward = build_reward(cfg.get("reward", {"type": "progress"}))

    coll_cfg = cfg.get("collision", {})
    car_length = float(coll_cfg.get("car_length", 0.58))
    car_width = float(coll_cfg.get("car_width", 0.31))
    collision = EDTSATCollisionDetector(
        half_l=car_length / 2.0,
        half_w=car_width / 2.0,
    )

    # "human" was a legacy alias for "online" in older YAML configs.
    raw_mode = render_mode if render_mode is not None else cfg.get("render_mode")
    resolved_mode = "online" if raw_mode == "human" else raw_mode

    if resolved_mode in ("online", "offline"):
        lidar_fov = 4.7  # default; updated below if a lidar sensor is configured
        for s_cfg in sensors_cfg:
            if s_cfg.get("type") == "lidar":
                lidar_fov = float(s_cfg.get("fov", 4.7))
                break
        renderer = RerunRenderer(lidar_fov=lidar_fov)
    else:
        renderer = NullRenderer()

    return ModularEnv(
        plant=plant,
        sensors=sensors,
        world_map=world_map,
        reward=reward,
        collision=collision,
        renderer=renderer,
        waypoint_provider=wp_provider,
        dt=float(cfg.get("dt", 0.01)),
        max_steps=int(cfg.get("max_steps", 3000)),
        render_mode=resolved_mode,
    )


