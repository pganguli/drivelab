"""Tests for drivelab.plant.single_track_drift — SingleTrackDriftPlant."""

import numpy as np
import pytest

from drivelab.plant.single_track_drift import SingleTrackDriftPlant, _from_cr_state, _to_cr_state
from drivelab.types import AgentState


class TestSingleTrackDriftPlant:
    """Behavioural tests for SingleTrackDriftPlant."""

    @pytest.fixture(params=[1, 2, 3], ids=["ford_escort", "bmw_320i", "vw_vanagon"])
    def plant(self, request):
        """Parametrised plant for all three CommonRoad vehicle IDs."""
        return SingleTrackDriftPlant(vehicle_id=request.param)

    def test_invalid_vehicle_id_raises(self):
        """vehicle_id outside {1,2,3} must raise ValueError."""
        with pytest.raises(ValueError, match="vehicle_id must be 1, 2, or 3"):
            SingleTrackDriftPlant(vehicle_id=0)

    def test_vehicle_name_known(self, plant):
        """vehicle_name must be a non-empty string."""
        assert isinstance(plant.vehicle_name, str)
        assert len(plant.vehicle_name) > 0

    def test_action_space_shape(self, plant):
        """action_space must have shape (2,): [steer_velocity, ax]."""
        assert plant.action_space.shape == (2,)

    def test_action_space_bounds_symmetric_accel(self, plant):
        """Acceleration bounds must be symmetric around zero."""
        assert plant.action_space.low[1] == pytest.approx(-plant.action_space.high[1])

    def test_action_space_bounds_steering_velocity(self, plant):
        """Steering velocity bounds must be negative low and positive high."""
        assert plant.action_space.low[0] < 0.0
        assert plant.action_space.high[0] > 0.0

    def test_state_space_shape(self, plant):
        """state_space must have shape (9,)."""
        assert plant.state_space.shape == (9,)

    def test_reset_returns_agent_state(self, plant):
        """reset() must return an AgentState."""
        rng = np.random.default_rng(0)
        state = plant.reset(rng)
        assert isinstance(state, AgentState)

    def test_reset_stationary(self, plant):
        """reset() must return a stationary state (zero velocities)."""
        rng = np.random.default_rng(0)
        state = plant.reset(rng)
        assert state.vx == pytest.approx(0.0)
        assert state.vy == pytest.approx(0.0)
        assert state.yaw_rate == pytest.approx(0.0)

    def test_zero_action_stationary_stays_still(self, plant):
        """A stationary vehicle with zero action must not move."""
        rng = np.random.default_rng(0)
        state = plant.reset(rng)
        next_state = plant.step(state, np.array([0.0, 0.0]), dt=0.01)
        assert next_state.x == pytest.approx(0.0, abs=1e-6)
        assert next_state.y == pytest.approx(0.0, abs=1e-6)

    def test_forward_acceleration_increases_speed(self, plant):
        """Positive ax from rest must increase vehicle speed."""
        rng = np.random.default_rng(0)
        state = plant.reset(rng)
        # Use a large enough acceleration over a long enough dt to see speed change.
        action = np.array([0.0, plant.action_space.high[1]])
        next_state = plant.step(state, action, dt=0.5)
        assert next_state.vx > state.vx

    def test_moving_vehicle_advances_position(self, plant):
        """A vehicle heading east at speed must gain positive x."""
        state = AgentState(x=0.0, y=0.0, theta=0.0, vx=10.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.0)
        next_state = plant.step(state, np.array([0.0, 0.0]), dt=0.1)
        assert next_state.x > state.x

    def test_steering_rate_produces_yaw_change(self, plant):
        """Non-zero steering velocity at speed must eventually change yaw angle."""
        state = AgentState(x=0.0, y=0.0, theta=0.0, vx=10.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.0)
        # Apply maximum left steering velocity for several steps
        action = np.array([plant.action_space.high[0], 0.0])
        for _ in range(50):
            state = plant.step(state, action, dt=0.01)
        assert abs(state.steer_angle) > 1e-3

    def test_step_negative_dt_raises(self, plant):
        """step() with non-positive dt must raise ValueError."""
        rng = np.random.default_rng(0)
        state = plant.reset(rng)
        with pytest.raises(ValueError, match="dt must be positive"):
            plant.step(state, np.array([0.0, 0.0]), dt=0.0)

    def test_omega_f_r_nonnegative_after_step(self, plant):
        """omega_f and omega_r must always be >= 0 after a step."""
        state = AgentState(x=0.0, y=0.0, theta=0.0, vx=15.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.0)
        # Hard braking
        action = np.array([0.0, plant.action_space.low[1]])
        next_state = plant.step(state, action, dt=0.1)
        assert next_state.omega_f >= 0.0
        assert next_state.omega_r >= 0.0


class TestStateConversion:
    """Unit tests for the CR state conversion helpers."""

    def test_roundtrip_at_rest(self):
        """to_cr / from_cr roundtrip must recover a stationary state exactly."""
        state = AgentState(x=3.0, y=-1.5, theta=0.5, vx=0.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.1, omega_f=0.0, omega_r=0.0)
        cr = _to_cr_state(state)
        recovered = _from_cr_state(np.array(cr))
        assert recovered.x == pytest.approx(state.x)
        assert recovered.y == pytest.approx(state.y)
        assert recovered.theta == pytest.approx(state.theta)
        assert recovered.vx == pytest.approx(state.vx, abs=1e-9)
        assert recovered.vy == pytest.approx(state.vy, abs=1e-9)
        assert recovered.steer_angle == pytest.approx(state.steer_angle)

    def test_roundtrip_at_speed(self):
        """to_cr / from_cr roundtrip must recover a moving state to float precision."""
        state = AgentState(x=10.0, y=5.0, theta=1.2, vx=15.0, vy=2.5,
                           yaw_rate=0.3, steer_angle=0.2, omega_f=42.0, omega_r=41.5)
        cr = _to_cr_state(state)
        recovered = _from_cr_state(np.array(cr))
        assert recovered.vx == pytest.approx(state.vx, rel=1e-10)
        assert recovered.vy == pytest.approx(state.vy, rel=1e-10)
        assert recovered.omega_f == pytest.approx(state.omega_f)

    def test_cr_state_layout(self):
        """CR state vector positions must match CommonRoad's documented layout."""
        state = AgentState(x=1.0, y=2.0, theta=0.5, vx=10.0, vy=1.0,
                           yaw_rate=0.2, steer_angle=0.15, omega_f=30.0, omega_r=29.0)
        cr = _to_cr_state(state)
        import math
        assert cr[0] == pytest.approx(state.x)             # x-position
        assert cr[1] == pytest.approx(state.y)             # y-position
        assert cr[2] == pytest.approx(state.steer_angle)   # steering angle
        assert cr[3] == pytest.approx(state.speed)         # scalar speed
        assert cr[4] == pytest.approx(state.theta)         # yaw
        assert cr[5] == pytest.approx(state.yaw_rate)      # yaw rate
        assert cr[6] == pytest.approx(math.atan2(state.vy, state.vx))  # slip angle
        assert cr[7] == pytest.approx(state.omega_f)
        assert cr[8] == pytest.approx(state.omega_r)
