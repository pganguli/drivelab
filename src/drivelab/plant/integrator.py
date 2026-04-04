"""ODE integrators for vehicle plant dynamics.

Provides a common :class:`BaseIntegrator` interface and four concrete
implementations covering accuracy vs. speed trade-offs:

* :class:`SciPyIntegrator` — adaptive, accuracy-first default (wraps ``scipy.integrate.solve_ivp``)
* :class:`RK4Integrator` — fixed-step 4th-order Runge-Kutta, fast training
* :class:`SubstepEulerIntegrator` — CARLA-parity multi-step forward Euler

Integrator selection guide::

    Evaluation / sim-to-real    -> SciPyIntegrator(method='DOP853', rtol=1e-10)
    General use (default)       -> SciPyIntegrator()          # RK45, rtol=1e-6
    Fast training               -> RK4Integrator()
    CARLA parity testing        -> SubstepEulerIntegrator(substeps=10)
    Stiff tyre transients       -> SciPyIntegrator(method='Radau')
"""

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]


class BaseIntegrator(ABC):
    """Abstract base class for all ODE integrators.

    All integrators expose a single :meth:`step` method that advances the
    ODE system by one control timestep ``dt``.
    """

    @abstractmethod
    def step(
        self,
        ode: Callable[[np.ndarray, np.ndarray], np.ndarray],
        state: np.ndarray,
        action: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the ODE system by one timestep.

        Args:
            ode:    Pure function ``f(state, action) -> dstate/dt``.
                    Must have no side effects.
            state:  Current state vector of shape ``(N,)``.
            action: Control input vector of shape ``(M,)``.
            dt:     Timestep in seconds (must be positive).

        Returns:
            Next state vector of shape ``(N,)``.

        Raises:
            ValueError: If ``dt`` is non-positive.
        """


class SciPyIntegrator(BaseIntegrator):
    """Accuracy-first integrator wrapping ``scipy.integrate.solve_ivp``.

    Uses adaptive sub-stepping within each control ``dt`` window.
    Suitable for evaluation, sim-to-real transfer, and stiff subsystems.

    Args:
        method:   SciPy solver method.  Choices:

                  * ``'RK45'``  — Dormand-Prince RK4(5), default.
                  * ``'DOP853'``— 8th-order, high-accuracy evaluation.
                  * ``'Radau'`` — implicit A-stable, stiff tyre transients.
                  * ``'LSODA'`` — auto stiff/non-stiff, mixed scenarios.
                  * ``'BDF'``   — implicit BDF, highly stiff FMU-adjacent ODEs.
        rtol:     Relative tolerance (default ``1e-6``).
        atol:     Absolute tolerance (default ``1e-8``).
        max_step: Maximum internal step size (default ``np.inf``).
    """

    VALID_METHODS = frozenset({"RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"})

    def __init__(
        self,
        method: str = "RK45",
        rtol: float = 1e-6,
        atol: float = 1e-8,
        max_step: float = np.inf,
    ) -> None:
        """Initialise the SciPy integrator with solver settings."""
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Unknown method '{method}'. Valid choices: {sorted(self.VALID_METHODS)}"
            )
        if rtol <= 0:
            raise ValueError(f"rtol must be positive, got {rtol}")
        if atol <= 0:
            raise ValueError(f"atol must be positive, got {atol}")
        self._kwargs = {
            "method": method,
            "rtol": rtol,
            "atol": atol,
            "max_step": max_step,
            "dense_output": False,
        }

    def step(
        self,
        ode: Callable[[np.ndarray, np.ndarray], np.ndarray],
        state: np.ndarray,
        action: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the ODE by ``dt`` using the configured SciPy solver.

        Args:
            ode:    Pure ODE function ``f(state, action) -> dstate/dt``.
            state:  Current state vector.
            action: Control input vector.
            dt:     Timestep in seconds.

        Returns:
            Next state vector.

        Raises:
            ValueError: If ``dt`` is non-positive.
            RuntimeError: If the SciPy solver fails to integrate.
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        sol = solve_ivp(
            fun=lambda _t, s: ode(s, action),
            t_span=(0.0, dt),
            y0=state,
            **self._kwargs,
        )
        if not sol.success:
            raise RuntimeError(
                f"SciPy solve_ivp failed at dt={dt}: {sol.message}"
            )
        return sol.y[:, -1]


class RK4Integrator(BaseIntegrator):
    """Fixed-step 4th-order Runge-Kutta integrator.

    Performs exactly 4 ODE evaluations per timestep.  O(dt⁴) global error
    with no adaptive step control.  Roughly 10x faster than
    :class:`SciPyIntegrator` and adequate for most training workloads.

    Use when :class:`SciPyIntegrator` throughput is a bottleneck.
    """

    def step(
        self,
        ode: Callable[[np.ndarray, np.ndarray], np.ndarray],
        state: np.ndarray,
        action: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the ODE by ``dt`` using classical 4th-order Runge-Kutta.

        Args:
            ode:    Pure ODE function ``f(state, action) -> dstate/dt``.
            state:  Current state vector.
            action: Control input vector.
            dt:     Timestep in seconds.

        Returns:
            Next state vector.

        Raises:
            ValueError: If ``dt`` is non-positive.
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        k1 = ode(state, action)
        k2 = ode(state + (dt / 2.0) * k1, action)
        k3 = ode(state + (dt / 2.0) * k2, action)
        k4 = ode(state + dt * k3, action)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class SubstepEulerIntegrator(BaseIntegrator):
    """Multi-step forward-Euler integrator matching CARLA's Chaos physics engine.

    Applies ``substeps`` forward-Euler sub-steps of size ``dt / substeps``.
    Use *only* when validating against CARLA baselines.

    Args:
        substeps: Number of sub-steps per control timestep (default ``10``).
                  At ``dt=0.01s``, ``substeps=10`` gives 1 ms sub-steps.
    """

    def __init__(self, substeps: int = 10) -> None:
        """Initialise with the requested number of sub-steps."""
        if substeps < 1:
            raise ValueError(f"substeps must be at least 1, got {substeps}")
        self.substeps = substeps

    def step(
        self,
        ode: Callable[[np.ndarray, np.ndarray], np.ndarray],
        state: np.ndarray,
        action: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the ODE by ``dt`` using ``substeps`` Euler sub-steps.

        Args:
            ode:    Pure ODE function ``f(state, action) -> dstate/dt``.
            state:  Current state vector.
            action: Control input vector.
            dt:     Timestep in seconds.

        Returns:
            Next state vector.

        Raises:
            ValueError: If ``dt`` is non-positive.
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        h = dt / self.substeps
        s = state.copy()
        for _ in range(self.substeps):
            s = s + h * ode(s, action)
        return s
