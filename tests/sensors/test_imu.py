"""Tests for drivelab.sensors.imu — IMUSensor."""

import pytest

from drivelab.sensors.imu import _G, IMUSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState


@pytest.fixture(name="imu")
def fixture_imu():
    """Return an IMUSensor instance with no noise."""
    return IMUSensor()


@pytest.fixture(name="world_stub")
def fixture_world_stub(loaded_map):
    """Return a minimal WorldState for IMU tests."""
    state = AgentState(x=1.2, y=1.2, theta=0, vx=0, vy=0, yaw_rate=0,
                       steer_angle=0)
    return WorldState(world_map=loaded_map, agent_states=[state],
                      waypoints=None, step=0, dt=0.01)


class TestIMUSensor:
    """Tests for IMUSensor."""

    def test_observation_space_shape(self, imu):
        """observation_space must be a Box of shape (6,): [ax,ay,az,p,q,r]."""
        import gymnasium as gym
        space = imu.observation_space
        assert isinstance(space, gym.spaces.Box)
        assert space.shape == (6,)

    def test_accel_shape(self, imu, world_stub):
        """accel observation must have shape (3,)."""
        state = world_stub.agent_states[0]
        obs = imu.observe_perfect(state, world_stub)
        assert obs["accel"].shape == (3,)

    def test_gyro_shape(self, imu, world_stub):
        """gyro observation must have shape (3,)."""
        state = world_stub.agent_states[0]
        obs = imu.observe_perfect(state, world_stub)
        assert obs["gyro"].shape == (3,)

    def test_gravity_on_z_axis(self, imu, world_stub):
        """accel z component must equal gravitational acceleration."""
        state = world_stub.agent_states[0]
        obs = imu.observe_perfect(state, world_stub)
        assert obs["accel"][2] == pytest.approx(_G)

    def test_yaw_rate_in_gyro_z(self, imu, loaded_map):
        """gyro z must reflect the state yaw_rate."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=2.0, vy=0,
                           yaw_rate=0.5, steer_angle=0)
        world = WorldState(world_map=loaded_map, agent_states=[state],
                           waypoints=None, step=0, dt=0.01)
        obs = imu.observe_perfect(state, world)
        assert obs["gyro"][2] == pytest.approx(0.5)

    def test_stationary_gyro_zero(self, imu, world_stub):
        """Stationary vehicle must have zero yaw rate in gyro."""
        state = world_stub.agent_states[0]
        obs = imu.observe_perfect(state, world_stub)
        assert obs["gyro"][2] == pytest.approx(0.0)
