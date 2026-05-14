"""Tests for drivelab.types — canonical data structures."""

import numpy as np
import pytest

from drivelab.types import AgentState, WaypointInfo, Waypoints


class TestAgentState:
    """Tests for AgentState dataclass."""

    def test_to_array_shape(self, zero_state):
        """to_array() must return a (9,) float64 array."""
        arr = zero_state.to_array()
        assert arr.shape == (9,)
        assert arr.dtype == np.float64

    def test_to_array_values(self):
        """to_array() must follow the canonical layout."""
        state = AgentState(x=1.0, y=2.0, theta=0.5, vx=3.0, vy=-0.1,
                           yaw_rate=0.2, steer_angle=0.1, omega_f=5.0, omega_r=4.9)
        arr = state.to_array()
        expected = [1.0, 2.0, 0.5, 3.0, -0.1, 0.2, 0.1, 5.0, 4.9]
        np.testing.assert_array_almost_equal(arr, expected)

    def test_from_array_roundtrip(self):
        """from_array(to_array(s)) must reproduce s exactly."""
        state = AgentState(x=1.5, y=-0.3, theta=1.2, vx=4.0, vy=0.1,
                           yaw_rate=-0.3, steer_angle=0.05, omega_f=10.0, omega_r=9.8)
        arr = state.to_array()
        restored = AgentState.from_array(arr)
        assert state.x == pytest.approx(restored.x)
        assert state.vy == pytest.approx(restored.vy)
        assert state.omega_r == pytest.approx(restored.omega_r)

    def test_from_array_wrong_shape_raises(self):
        """from_array() must raise ValueError for non-(9,) input."""
        with pytest.raises(ValueError, match="Expected state array"):
            AgentState.from_array(np.zeros(8))

    def test_speed_property(self):
        """speed must equal sqrt(vx² + vy²)."""
        state = AgentState(x=0, y=0, theta=0, vx=3.0, vy=4.0, yaw_rate=0,
                           steer_angle=0)
        assert state.speed == pytest.approx(5.0)

    def test_speed_zero_at_rest(self, zero_state):
        """speed must be 0 when the vehicle is stationary."""
        assert zero_state.speed == pytest.approx(0.0)

    def test_state_dim_constant(self):
        """STATE_DIM class variable must be 9."""
        assert AgentState.STATE_DIM == 9

    def test_frozen(self):
        """AgentState must be immutable (frozen dataclass)."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0,
                           steer_angle=0)
        with pytest.raises(AttributeError):
            state.x = 1.0  # type: ignore[misc]


class TestWaypoints:
    """Tests for Waypoints dataclass."""

    def test_col_retrieval(self, simple_waypoints):
        """col() must return the correct column."""
        xs = simple_waypoints.col("x")
        assert xs.shape == (20,)
        np.testing.assert_array_equal(xs, simple_waypoints.data[:, 0])

    def test_col_invalid_key_raises(self, simple_waypoints):
        """col() must raise KeyError for an unknown column name."""
        with pytest.raises(KeyError):
            simple_waypoints.col("nonexistent")

    def test_wrong_column_count_raises(self):
        """Waypoints must raise ValueError when column count mismatches data."""
        with pytest.raises(ValueError, match="Column count mismatch"):
            Waypoints(data=np.zeros((5, 3)), columns=["x", "y"])

    def test_1d_data_raises(self):
        """Waypoints must raise ValueError for non-2D data."""
        with pytest.raises(ValueError, match="must be 2-D"):
            Waypoints(data=np.zeros(5), columns=["x"])


class TestWaypointInfo:
    """Tests for WaypointInfo frozen dataclass."""

    def test_frozen(self):
        """WaypointInfo must be immutable."""
        wp = WaypointInfo(index=0, cte=0.1, heading_error=0.0,
                          progress=1.0, delta_progress=0.5,
                          lookahead=np.array([1.0, 0.0]))
        with pytest.raises(AttributeError):
            wp.index = 1  # type: ignore[misc]
