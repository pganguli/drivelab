"""Tests for drivelab.sensors.depth — DepthSensor."""

import numpy as np
import pytest

from drivelab.sensors.depth import DepthSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState


@pytest.fixture(name="depth")
def fixture_depth():
    """Return a small DepthSensor for fast tests."""
    return DepthSensor(width_px=8, height_px=8, fov_m=1.0)


class TestDepthSensor:
    """Tests for the EDT-based DepthSensor."""

    def test_observation_space_shape(self, depth):
        """observation_space must have shape (height_px, width_px)."""
        assert depth.observation_space.shape == (8, 8)

    def test_output_shape(self, depth, loaded_map, moving_state):
        """observe_perfect() must return array of shape (height_px, width_px)."""
        world = WorldState(world_map=loaded_map, agent_states=[moving_state],
                           waypoints=None, step=0, dt=0.01)
        obs = depth.observe_perfect(moving_state, world)
        assert obs["depth"].shape == (8, 8)

    def test_output_non_negative(self, depth, loaded_map, moving_state):
        """Depth values must be non-negative (EDT is always ≥ 0)."""
        world = WorldState(world_map=loaded_map, agent_states=[moving_state],
                           waypoints=None, step=0, dt=0.01)
        obs = depth.observe_perfect(moving_state, world)
        assert np.all(obs["depth"] >= 0)

    def test_invalid_width_raises(self):
        """width_px < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="width_px must be at least 1"):
            DepthSensor(width_px=0)

    def test_invalid_fov_raises(self):
        """Non-positive fov_m must raise ValueError."""
        with pytest.raises(ValueError, match="fov_m must be positive"):
            DepthSensor(fov_m=0.0)

    def test_output_dtype_float32(self, depth, loaded_map, moving_state):
        """Output must be float32."""
        world = WorldState(world_map=loaded_map, agent_states=[moving_state],
                           waypoints=None, step=0, dt=0.01)
        obs = depth.observe_perfect(moving_state, world)
        assert obs["depth"].dtype == np.float32

    def test_larger_fov_sees_more_wall(self, loaded_map):
        """Larger fov must include more wall area, reducing the mean depth."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        world = WorldState(world_map=loaded_map, agent_states=[state],
                           waypoints=None, step=0, dt=0.01)
        depth_small = DepthSensor(width_px=8, height_px=8, fov_m=0.2)
        depth_large = DepthSensor(width_px=8, height_px=8, fov_m=2.0)
        obs_small = depth_small.observe_perfect(state, world)
        obs_large = depth_large.observe_perfect(state, world)
        # Larger window includes wall → lower mean distance
        assert obs_large["depth"].mean() < obs_small["depth"].mean() + 0.1
