"""Tests for drivelab.plant.dynamic_bicycle_pacejka."""

import numpy as np
import pytest

from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
from drivelab.types import AgentState


class TestDynamicBicyclePacejka:
    """Tests for the DynamicBicyclePacejka plant."""

    @pytest.fixture(autouse=True)
    def setup(self, f1tenth_params):
        """Create a plant instance for each test."""
        self.plant = DynamicBicyclePacejka(params=f1tenth_params)

    def test_reset_returns_zero_velocities(self):
        """reset() must return a stationary state."""
        rng = np.random.default_rng(42)
        state = self.plant.reset(rng)
        assert state.vx == pytest.approx(0.0)
        assert state.vy == pytest.approx(0.0)
        assert state.yaw_rate == pytest.approx(0.0)

    def test_zero_action_stationary_stays_still(self):
        """A stationary vehicle with zero action must not move."""
        rng = np.random.default_rng(0)
        state = self.plant.reset(rng)
        next_state = self.plant.step(state, np.array([0.0, 0.0]), 0.01)
        assert next_state.x == pytest.approx(0.0, abs=1e-9)
        assert next_state.y == pytest.approx(0.0, abs=1e-9)

    def test_forward_acceleration_increases_vx(self):
        """Positive acceleration from rest must increase longitudinal speed."""
        rng = np.random.default_rng(0)
        state = self.plant.reset(rng)
        action = np.array([0.0, 3.0])
        next_state = self.plant.step(state, action, 0.1)
        assert next_state.vx > state.vx

    def test_vehicle_moves_in_heading_direction(self):
        """A vehicle heading east must gain positive x when accelerating."""
        state = AgentState(x=0.0, y=0.0, theta=0.0, vx=2.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.0)
        action = np.array([0.0, 0.0])
        next_state = self.plant.step(state, action, 0.1)
        assert next_state.x > state.x

    def test_steering_produces_yaw_rate(self):
        """Steering input at speed must produce nonzero yaw rate."""
        state = AgentState(x=0.0, y=0.0, theta=0.0, vx=3.0, vy=0.0,
                           yaw_rate=0.0, steer_angle=0.0)
        action = np.array([0.2, 0.0])  # steer right
        for _ in range(10):
            state = self.plant.step(state, action, 0.01)
        assert abs(state.yaw_rate) > 0.01

    def test_action_space_bounds(self):
        """action_space bounds must be consistent with vehicle params."""
        p = self.plant.params
        low = self.plant.action_space.low
        high = self.plant.action_space.high
        assert low[0] == pytest.approx(-p.max_steer)
        assert high[0] == pytest.approx(p.max_steer)
        assert low[1] == pytest.approx(-p.max_decel)
        assert high[1] == pytest.approx(p.max_accel)

    def test_state_space_shape(self):
        """state_space must have shape (9,)."""
        assert self.plant.state_space.shape == (9,)

    def test_step_negative_dt_raises(self):
        """step() with non-positive dt must raise ValueError."""
        rng = np.random.default_rng(0)
        state = self.plant.reset(rng)
        with pytest.raises(ValueError, match="dt must be positive"):
            self.plant.step(state, np.array([0.0, 0.0]), 0.0)


class TestBasePlant:
    """Tests for BasePlant base-class behaviours via a minimal subclass."""

    def test_invalid_params_type_raises(self):
        """Passing a non-VehicleParams object must raise TypeError."""
        from drivelab.plant.base import BasePlant
        import gymnasium as gym

        class _StubPlant(BasePlant):
            @property
            def action_space(self):
                return gym.spaces.Box(
                    low=np.array([-1.0, -1.0], dtype=np.float32),
                    high=np.array([1.0, 1.0], dtype=np.float32),
                    dtype=np.float32,
                )
            def reset(self, rng):
                return AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)

        with pytest.raises(TypeError, match="VehicleParams"):
            _StubPlant(params="not_a_VehicleParams")

    def test_base_ode_raises_not_implemented(self, f1tenth_params):
        """Calling _ode on a plant that doesn't override it must raise NotImplementedError."""
        from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
        plant = DynamicBicyclePacejka(params=f1tenth_params)
        with pytest.raises(NotImplementedError):
            # DynamicBicyclePacejka overrides step() but not _ode(); call base directly
            plant.__class__.__bases__[0]._ode(plant, np.zeros(9), np.zeros(2))

    def test_base_step_uses_integrator(self, f1tenth_params):
        """BasePlant.step must call the integrator via the _ode method."""
        from drivelab.plant.base import BasePlant
        import gymnasium as gym

        class _ZeroODEPlant(BasePlant):
            @property
            def action_space(self):
                return gym.spaces.Box(
                    low=np.array([-1.0, -1.0], dtype=np.float32),
                    high=np.array([1.0, 1.0], dtype=np.float32),
                    dtype=np.float32,
                )
            def reset(self, rng):
                return AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
            def _ode(self, state, action):
                return np.zeros(9)

        plant = _ZeroODEPlant(params=f1tenth_params)
        state = plant.reset(np.random.default_rng(0))
        next_state = plant.step(state, np.zeros(2), dt=0.01)
        assert isinstance(next_state, AgentState)
