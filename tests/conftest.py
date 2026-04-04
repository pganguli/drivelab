"""Shared pytest fixtures for the drivelab test suite."""

import imageio.v3 as iio
import numpy as np
import pytest
import yaml

from drivelab.collision.edt_sat import EDTSATCollisionDetector
from drivelab.envs.base_env import ModularEnv
from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
from drivelab.rendering.null_renderer import NullRenderer
from drivelab.reward.progress import ProgressReward
from drivelab.sensors.base import SensorSuite
from drivelab.sensors.lidar import LidarSensor
from drivelab.types import AgentState, VehicleParams, Waypoints
from drivelab.world.png_yaml_map import PNGYAMLMap


@pytest.fixture(name="f1tenth_params")
def fixture_f1tenth_params() -> VehicleParams:
    """Return F1Tenth vehicle parameters for testing."""
    return VehicleParams(
        m=3.47, iz=0.04475, h_cg=0.074,
        lf=0.15875, lr=0.17145,
        b=1.0, c=1.6, d=1.0,
        max_steer=0.4189, max_accel=9.51, max_decel=8.26,
        wheel_radius=0.049,
    )


@pytest.fixture(name="zero_state")
def fixture_zero_state() -> AgentState:
    """Return a stationary AgentState at the origin."""
    return AgentState(x=0.0, y=0.0, theta=0.0, vx=0.0, vy=0.0, yaw_rate=0.0,
                      steer_angle=0.0)


@pytest.fixture(name="moving_state")
def fixture_moving_state() -> AgentState:
    """Return an AgentState moving forward at 3 m/s."""
    return AgentState(x=1.0, y=1.0, theta=0.0, vx=3.0, vy=0.0, yaw_rate=0.0,
                      steer_angle=0.0)


@pytest.fixture(name="simple_map_path")
def fixture_simple_map_path(tmp_path) -> str:
    """Create a minimal 50x50 test map with walls at the borders.

    Layout:
    - Outer 2-pixel border: occupied (black = 0)
    - Interior 46x46: free (white = 255)
    Start pose at centre (1.2, 1.2, 0.0) given 0.05 m/pixel.
    """
    size = 50
    img = np.ones((size, size), dtype=np.uint8) * 255
    img[:2, :] = 0    # top wall
    img[-2:, :] = 0   # bottom wall
    img[:, :2] = 0    # left wall
    img[:, -2:] = 0   # right wall

    png_path = tmp_path / "test.png"
    iio.imwrite(str(png_path), img)

    cfg = {
        "image":           "test.png",
        "resolution":      0.05,
        "origin":          [0.0, 0.0, 0.0],
        "negate":          0,
        "occupied_thresh": 0.65,
        "free_thresh":     0.196,
        "start_poses":     [[1.2, 1.2, 0.0]],
        "track_width":     1.5,
    }
    yaml_path = tmp_path / "test.yaml"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh)
    return str(yaml_path)


@pytest.fixture(name="loaded_map")
def fixture_loaded_map(simple_map_path) -> PNGYAMLMap:
    """Return a loaded PNGYAMLMap from the simple test map."""
    m = PNGYAMLMap()
    m.load(simple_map_path)
    return m


@pytest.fixture(name="simple_waypoints")
def fixture_simple_waypoints() -> Waypoints:
    """Return a small circular waypoint sequence."""
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    xs = 1.2 + 0.5 * np.cos(angles)
    ys = 1.2 + 0.5 * np.sin(angles)
    s_vals = np.linspace(0, 2 * np.pi * 0.5, 20)
    data = np.stack([xs, ys, s_vals], axis=-1)
    return Waypoints(data=data, columns=["x", "y", "s"])


@pytest.fixture(name="minimal_env")
def fixture_minimal_env(loaded_map, f1tenth_params) -> ModularEnv:
    """Return a minimal ModularEnv for integration testing."""
    plant = DynamicBicyclePacejka(params=f1tenth_params)
    sensors = SensorSuite([LidarSensor(num_beams=10, fov=3.14, max_range=5.0)])
    collision = EDTSATCollisionDetector(half_l=0.29, half_w=0.155)
    reward = ProgressReward(scale=1.0)
    renderer = NullRenderer()
    return ModularEnv(
        plant=plant,
        sensors=sensors,
        world_map=loaded_map,
        reward=reward,
        collision=collision,
        renderer=renderer,
        dt=0.01,
        max_steps=50,
    )
