"""Tests for drivelab.plant.integrator — ODE integrators."""

import numpy as np
import pytest

from drivelab.plant.integrator import (
    RK4Integrator,
    SciPyIntegrator,
    SubstepEulerIntegrator,
)


def _const_ode(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Constant ODE: dstate/dt = [1, 2]."""
    _ = action
    return np.array([1.0, 2.0])


def _linear_decay_ode(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Linear decay: dx/dt = -x (exact solution: x(t) = x0 * exp(-t))."""
    _ = action
    return -state


class TestSciPyIntegrator:
    """Tests for SciPyIntegrator."""

    def test_constant_ode(self):
        """Constant ODE must integrate exactly."""
        integ = SciPyIntegrator()
        result = integ.step(_const_ode, np.array([0.0, 0.0]), np.array([0.0]), 1.0)
        np.testing.assert_allclose(result, [1.0, 2.0], rtol=1e-5)

    def test_exponential_decay(self):
        """Exponential decay must match analytical solution."""
        integ = SciPyIntegrator(rtol=1e-10, atol=1e-12)
        x0 = np.array([1.0])
        result = integ.step(_linear_decay_ode, x0, np.array([0.0]), 1.0)
        np.testing.assert_allclose(result, [np.exp(-1.0)], rtol=1e-6)

    def test_negative_dt_raises(self):
        """Negative dt must raise ValueError."""
        integ = SciPyIntegrator()
        with pytest.raises(ValueError, match="dt must be positive"):
            integ.step(_const_ode, np.array([0.0]), np.array([0.0]), -0.01)

    def test_zero_dt_raises(self):
        """Zero dt must raise ValueError."""
        integ = SciPyIntegrator()
        with pytest.raises(ValueError, match="dt must be positive"):
            integ.step(_const_ode, np.array([0.0]), np.array([0.0]), 0.0)

    def test_invalid_method_raises(self):
        """Unknown method must raise ValueError at construction."""
        with pytest.raises(ValueError, match="Unknown method"):
            SciPyIntegrator(method="euler")

    def test_nonpositive_rtol_raises(self):
        """Non-positive rtol must raise ValueError."""
        with pytest.raises(ValueError, match="rtol must be positive"):
            SciPyIntegrator(rtol=0.0)

    def test_dop853_method(self):
        """DOP853 method must produce accurate results."""
        integ = SciPyIntegrator(method="DOP853", rtol=1e-10)
        x0 = np.array([2.0])
        result = integ.step(_linear_decay_ode, x0, np.array([0.0]), 0.5)
        np.testing.assert_allclose(result, [2.0 * np.exp(-0.5)], rtol=1e-7)


class TestRK4Integrator:
    """Tests for RK4Integrator."""

    def test_constant_ode(self):
        """Constant ODE must integrate exactly (RK4 is exact for linear)."""
        integ = RK4Integrator()
        result = integ.step(_const_ode, np.array([0.0, 0.0]), np.array([0.0]), 1.0)
        np.testing.assert_allclose(result, [1.0, 2.0], rtol=1e-10)

    def test_exponential_decay(self):
        """Exponential decay must match analytical within RK4 accuracy."""
        integ = RK4Integrator()
        x0 = np.array([1.0])
        result = integ.step(_linear_decay_ode, x0, np.array([0.0]), 0.1)
        np.testing.assert_allclose(result, [np.exp(-0.1)], rtol=1e-6)

    def test_negative_dt_raises(self):
        """Negative dt must raise ValueError."""
        integ = RK4Integrator()
        with pytest.raises(ValueError, match="dt must be positive"):
            integ.step(_const_ode, np.array([0.0]), np.array([0.0]), -1.0)

    def test_matches_scipy_on_linear_ode(self):
        """RK4 and SciPy must agree on a linear ODE to within 1e-4."""
        rk4 = RK4Integrator()
        scipy = SciPyIntegrator(rtol=1e-10)
        state = np.array([1.0, 2.0])
        action = np.array([0.0])
        dt = 0.01
        r_rk4 = rk4.step(_linear_decay_ode, state, action, dt)
        r_scipy = scipy.step(_linear_decay_ode, state, action, dt)
        np.testing.assert_allclose(r_rk4, r_scipy, rtol=1e-4)


class TestSubstepEulerIntegrator:
    """Tests for SubstepEulerIntegrator."""

    def test_constant_ode(self):
        """Constant ODE must integrate exactly regardless of substeps."""
        integ = SubstepEulerIntegrator(substeps=10)
        result = integ.step(_const_ode, np.array([0.0, 0.0]), np.array([0.0]), 1.0)
        np.testing.assert_allclose(result, [1.0, 2.0], rtol=1e-10)

    def test_exponential_decay_converges(self):
        """With enough substeps, Euler should approximate exact solution."""
        integ = SubstepEulerIntegrator(substeps=1000)
        x0 = np.array([1.0])
        result = integ.step(_linear_decay_ode, x0, np.array([0.0]), 1.0)
        np.testing.assert_allclose(result, [np.exp(-1.0)], rtol=1e-2)

    def test_invalid_substeps_raises(self):
        """substeps < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="substeps must be at least 1"):
            SubstepEulerIntegrator(substeps=0)

    def test_negative_dt_raises(self):
        """Negative dt must raise ValueError."""
        integ = SubstepEulerIntegrator()
        with pytest.raises(ValueError, match="dt must be positive"):
            integ.step(_const_ode, np.array([0.0]), np.array([0.0]), -1.0)
