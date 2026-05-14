"""Shared pytest fixtures for the drivelab test suite."""

import imageio.v3 as iio
import numpy as np
import pytest
import yaml

from drivelab.collision.edt_sat import EDTSATCollisionDetector
from drivelab.envs.base_env import ModularEnv
from drivelab.plant.single_track_drift import SingleTrackDriftPlant
from drivelab.rendering.null_renderer import NullRenderer
from drivelab.reward.progress import ProgressReward
from drivelab.sensors.base import SensorSuite
from drivelab.sensors.lidar import LidarSensor
from drivelab.types import AgentState, Waypoints
from drivelab.world.png_yaml_map import PNGYAMLMap


@pytest.fixture(name="plant_vehicle2")
def fixture_plant_vehicle2() -> SingleTrackDriftPlant:
    """Return a BMW 320i (vehicle_id=2) plant for testing."""
    return SingleTrackDriftPlant(vehicle_id=2)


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
def fixture_minimal_env(loaded_map, plant_vehicle2) -> ModularEnv:
    """Return a minimal ModularEnv for integration testing."""
    sensors = SensorSuite([LidarSensor(num_beams=10, fov=3.14, max_range=5.0)])
    # BMW 320i: l=4.298 m, w=1.674 m
    collision = EDTSATCollisionDetector(half_l=2.149, half_w=0.837)
    reward = ProgressReward(scale=1.0)
    renderer = NullRenderer()
    return ModularEnv(
        plant=plant_vehicle2,
        sensors=sensors,
        world_map=loaded_map,
        reward=reward,
        collision=collision,
        renderer=renderer,
        dt=0.01,
        max_steps=50,
    )
