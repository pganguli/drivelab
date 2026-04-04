"""Tests for drivelab.sensors.gps — GPSSensor."""

import pytest

from drivelab.sensors.gps import GPSSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState


@pytest.fixture(name="gps")
def fixture_gps():
    """Return a GPSSensor with no noise."""
    return GPSSensor()


class TestGPSSensor:
    """Tests for GPSSensor."""

    def test_observation_space_shape(self, gps):
        """observation_space must be a Box of shape (4,): [x, y, speed, valid]."""
        import gymnasium as gym
        space = gps.observation_space
        assert isinstance(space, gym.spaces.Box)
        assert space.shape == (4,)

    def test_perfect_obs_returns_true_position(self, gps, loaded_map):
        """observe_perfect() must return the agent's true position."""
        state = AgentState(x=1.5, y=2.3, theta=0.1, vx=3.0, vy=0,
                           yaw_rate=0, steer_angle=0)
        world = WorldState(world_map=loaded_map, agent_states=[state],
                           waypoints=None, step=0, dt=0.01)
        obs = gps.observe_perfect(state, world)
        assert obs["x"] == pytest.approx(1.5, rel=1e-4)
        assert obs["y"] == pytest.approx(2.3, rel=1e-4)

    def test_valid_flag_is_one(self, gps, loaded_map):
        """valid flag must be 1.0 for perfect GPS."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        world = WorldState(world_map=loaded_map, agent_states=[state],
                           waypoints=None, step=0, dt=0.01)
        obs = gps.observe_perfect(state, world)
        assert float(obs["valid"]) == pytest.approx(1.0)

    def test_speed_matches_state(self, gps, loaded_map):
        """speed observation must match state.speed."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=3.0, vy=4.0,
                           yaw_rate=0, steer_angle=0)
        world = WorldState(world_map=loaded_map, agent_states=[state],
                           waypoints=None, step=0, dt=0.01)
        obs = gps.observe_perfect(state, world)
        assert float(obs["speed"]) == pytest.approx(5.0, rel=1e-4)
