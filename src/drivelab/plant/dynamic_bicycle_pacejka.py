"""Dynamic single-track (Pacejka) plant.

Physics are implemented in :mod:`drivelab.plant._ode_kernels` as a
Numba-compiled RK4+ST kernel.  The model includes:

* Linearised Pacejka lateral tire forces
* Normal load transfer under longitudinal acceleration
* Kinematic fallback at very low speed (< 0.1 m/s)

drivelab canonical state layout::

    [x, y, theta, vx, vy, yaw_rate, steer_angle, omega_f, omega_r]

Action::

    [target_delta (rad), ax (m/s²)]
"""

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.plant._ode_kernels import st_rk4_step
from drivelab.plant.base import BasePlant
from drivelab.types import AgentState, VehicleParams


class DynamicBicyclePacejka(BasePlant):
    """Dynamic bicycle model with linearised Pacejka tires.

    Physics run entirely in a Numba-compiled RK4 kernel; no external
    vehicle-model library is required.

    Args:
        params: Vehicle parameters.
    """

    def __init__(self, params: VehicleParams) -> None:
        """Initialise the dynamic bicycle plant."""
        super().__init__(params, integrator=None)
        p = params
        # Equal front/rear cornering stiffness (simplified Pacejka).
        self._mu = p.d
        self._cornering_stiffness_f = p.b * p.c
        self._cornering_stiffness_r = p.b * p.c
        self._lf = p.lf
        self._lr = p.lr
        self._h_cg = p.h_cg
        self._mass = p.m
        self._yaw_inertia = p.iz
        self._steer_tau = p.dt_steer
        self._max_steer = p.max_steer
        self._state_buf = np.zeros(AgentState.STATE_DIM, dtype=np.float64)
        self._action_space = self._make_action_space(p)

    @property
    def action_space(self) -> gym.spaces.Box:
        """Return the cached action space: ``[target_delta (rad), ax (m/s²)]``."""
        return self._action_space

    def step(self, state: AgentState, action: np.ndarray, dt: float) -> AgentState:
        """Advance the plant using the compiled RK4+ST kernel."""
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        state.fill_array(self._state_buf)
        s_next = st_rk4_step(
            self._state_buf, action.astype(np.float64), dt,
            self._mu, self._cornering_stiffness_f, self._cornering_stiffness_r,
            self._lf, self._lr, self._h_cg,
            self._mass, self._yaw_inertia, self._steer_tau, self._max_steer,
        )
        return AgentState._from_array_unchecked(s_next)

    def reset(self, rng: np.random.Generator) -> AgentState:
        """Return a stationary initial state with zero pose and velocities.

        Args:
            rng: Random generator (unused; initial state is deterministic).

        Returns:
            Zero-pose :class:`AgentState` at rest.
        """
        _ = rng  # intentionally unused — pose set by environment at reset
        return AgentState(
            x=0.0, y=0.0, theta=0.0,
            vx=0.0, vy=0.0, yaw_rate=0.0,
            steer_angle=0.0,
        )

