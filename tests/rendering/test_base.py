"""Tests for drivelab.rendering.base — EnvState and lidar_to_xy."""

import numpy as np
import pytest

from drivelab.rendering.base import EnvState, lidar_to_xy
from drivelab.types import AgentState


class TestEnvState:
    """Tests for the EnvState dataclass."""

    def test_ego_state_returns_first_agent(self, loaded_map):
        """ego_state() must return the first element of agent_states."""
        state = AgentState(x=1.0, y=2.0, theta=0.5, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        env_state = EnvState(
            world_map=loaded_map,
            agent_states=[state],
            observations=[{}],
            step=0,
            last_reward=0.0,
            clearance=1.0,
        )
        assert env_state.ego_state() is state

    def test_ego_state_empty_raises(self, loaded_map):
        """ego_state() must raise IndexError when agent_states is empty."""
        env_state = EnvState(
            world_map=loaded_map,
            agent_states=[],
            observations=[],
            step=0,
            last_reward=0.0,
            clearance=0.0,
        )
        with pytest.raises(IndexError):
            env_state.ego_state()


class TestLidarToXY:
    """Tests for the lidar_to_xy utility function."""

    def test_output_shape(self):
        """lidar_to_xy must return an (N, 2) array."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        ranges = np.ones(10)
        angles = np.linspace(-1.0, 1.0, 10)
        pts = lidar_to_xy(ranges, state, angles)
        assert pts.shape == (10, 2)

    def test_straight_ahead_beam(self):
        """A beam at angle=0 with range r should land at (x+r, y)."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        pts = lidar_to_xy(np.array([2.0]), state, np.array([0.0]))
        np.testing.assert_allclose(pts[0], [2.0, 0.0], atol=1e-9)

    def test_heading_rotation_applied(self):
        """Heading theta must rotate the point cloud correctly."""
        state = AgentState(x=0, y=0, theta=np.pi / 2, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        # beam at relative angle=0, range=1 → world direction = pi/2 → lands at (0, 1)
        pts = lidar_to_xy(np.array([1.0]), state, np.array([0.0]))
        np.testing.assert_allclose(pts[0], [0.0, 1.0], atol=1e-9)
