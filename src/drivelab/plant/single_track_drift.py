"""Single-track drift plant backed by CommonRoad's vehicle_dynamics_std model.

Physics are provided entirely by the CommonRoad vehicle-models library:

    vehiclemodels.vehicle_dynamics_std — single-track drift ODE (9 states)

State layout inside CommonRoad (internal, not exposed to the rest of drivelab):

    [0]=x  [1]=y  [2]=steer_angle  [3]=speed  [4]=yaw  [5]=yaw_rate
    [6]=slip_angle  [7]=omega_f  [8]=omega_r

drivelab canonical AgentState layout (what all sensors/rewards/collision see):

    [0]=x  [1]=y  [2]=theta  [3]=vx  [4]=vy  [5]=yaw_rate
    [6]=steer_angle  [7]=omega_f  [8]=omega_r

Action (CommonRoad native):

    [0] = steering_velocity  (rad/s)   — clipped internally by steering constraints
    [1] = longitudinal_accel (m/s²)    — clipped internally by acceleration constraints

Integration:

    scipy.integrate.solve_ivp with method='LSODA', matching the integrator used
    in CommonRoad's own test suite (odeint = LSODA under the hood).

Available vehicles (CommonRoad parameter sets):

    vehicle_id=1  Ford Escort   (m=1226 kg, lwb=2.39 m)
    vehicle_id=2  BMW 320i      (m=1301 kg, lwb=2.71 m)  ← default
    vehicle_id=3  VW Vanagon    (m=1800 kg, lwb=2.92 m)
"""

import math

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]
from vehiclemodels.parameters_vehicle1 import parameters_vehicle1
from vehiclemodels.parameters_vehicle2 import parameters_vehicle2
from vehiclemodels.parameters_vehicle3 import parameters_vehicle3
from vehiclemodels.vehicle_dynamics_std import vehicle_dynamics_std

from drivelab.plant.base import BasePlant
from drivelab.types import AgentState


class SingleTrackDriftPlant(BasePlant):
    """Vehicle plant backed by CommonRoad's single-track drift model.

    Physics (ODE, tire forces, constraints) are delegated entirely to
    :func:`vehiclemodels.vehicle_dynamics_std`.  drivelab handles the
    Gymnasium wrapper, state format conversion, and scipy integration.

    Args:
        vehicle_id: CommonRoad vehicle parameter set (1, 2, or 3).
                    Defaults to 2 (BMW 320i).
        rtol:       Relative tolerance for LSODA (default ``1e-6``).
        atol:       Absolute tolerance for LSODA (default ``1e-8``).
    """

    _LOADERS = {
        1: parameters_vehicle1,
        2: parameters_vehicle2,
        3: parameters_vehicle3,
    }
    VEHICLE_NAMES = {
        1: "Ford Escort",
        2: "BMW 320i",
        3: "VW Vanagon",
    }

    def __init__(
        self,
        vehicle_id: int = 2,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> None:
        """Load CommonRoad parameters and build the Gymnasium action space."""
        if vehicle_id not in self._LOADERS:
            raise ValueError(
                f"vehicle_id must be 1, 2, or 3, got {vehicle_id}. "
                f"Available: {list(self.VEHICLE_NAMES.values())}"
            )
        self._vehicle_id = vehicle_id
        self._p = self._LOADERS[vehicle_id]()
        self._rtol = rtol
        self._atol = atol

        p = self._p
        self._action_space = gym.spaces.Box(
            low=np.array([p.steering.v_min, -p.longitudinal.a_max], dtype=np.float32),
            high=np.array([p.steering.v_max, p.longitudinal.a_max], dtype=np.float32),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def vehicle_id(self) -> int:
        """CommonRoad vehicle ID (1=Ford Escort, 2=BMW 320i, 3=VW Vanagon)."""
        return self._vehicle_id

    @property
    def vehicle_name(self) -> str:
        """Human-readable name of the selected vehicle."""
        return self.VEHICLE_NAMES[self._vehicle_id]

    @property
    def action_space(self) -> gym.spaces.Box:
        """CommonRoad action space: ``[steer_velocity (rad/s), ax (m/s²)]``."""
        return self._action_space

    # ------------------------------------------------------------------
    # Gymnasium plant interface
    # ------------------------------------------------------------------

    def reset(self, rng: np.random.Generator) -> AgentState:
        """Return a stationary initial state.

        The environment will override x, y, theta with a map start pose.

        Args:
            rng: Random generator (unused; initial dynamic state is deterministic).

        Returns:
            Zero-velocity :class:`AgentState` at the origin.
        """
        _ = rng  # pose set by environment at reset
        return AgentState(
            x=0.0, y=0.0, theta=0.0,
            vx=0.0, vy=0.0, yaw_rate=0.0,
            steer_angle=0.0, omega_f=0.0, omega_r=0.0,
        )

    def step(self, state: AgentState, action: np.ndarray, dt: float) -> AgentState:
        """Advance the vehicle by ``dt`` seconds using CommonRoad STD + LSODA.

        Args:
            state:  Current agent state (drivelab canonical format).
            action: ``[steer_velocity (rad/s), ax (m/s²)]`` — CommonRoad native.
            dt:     Control timestep in seconds (must be positive).

        Returns:
            Next :class:`AgentState` after integration.

        Raises:
            ValueError:   If ``dt`` is non-positive.
            RuntimeError: If LSODA fails to converge.
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")

        cr_y0 = _to_cr_state(state)
        u = [float(action[0]), float(action[1])]
        p = self._p

        def ode(t: float, y: np.ndarray) -> list[float]:
            # vehicle_dynamics_std mutates x in-place (wheel-spin clamp),
            # so pass a list copy to avoid corrupting solve_ivp's internal array.
            return vehicle_dynamics_std(list(y), u, p)

        sol = solve_ivp(
            fun=ode,
            t_span=(0.0, dt),
            y0=cr_y0,
            method="LSODA",
            rtol=self._rtol,
            atol=self._atol,
            dense_output=False,
        )
        if not sol.success:
            raise RuntimeError(
                f"LSODA integration failed at dt={dt}: {sol.message}"
            )

        return _from_cr_state(sol.y[:, -1])


# ---------------------------------------------------------------------------
# State conversion helpers (module-level for clarity)
# ---------------------------------------------------------------------------


def _to_cr_state(state: AgentState) -> list[float]:
    """Convert a drivelab :class:`AgentState` to the CommonRoad STD state vector.

    CommonRoad STD layout:
        [x, y, steer_angle, speed, yaw, yaw_rate, slip_angle, omega_f, omega_r]
    """
    v = math.sqrt(state.vx ** 2 + state.vy ** 2)
    beta = math.atan2(state.vy, state.vx) if v > 1e-9 else 0.0
    return [
        state.x,           # x
        state.y,           # y
        state.steer_angle, # steering angle
        v,                 # speed (scalar)
        state.theta,       # yaw angle
        state.yaw_rate,    # yaw rate
        beta,              # slip angle at CoG
        state.omega_f,     # front wheel angular speed
        state.omega_r,     # rear wheel angular speed
    ]


def _from_cr_state(cr: np.ndarray) -> AgentState:
    """Convert a CommonRoad STD state vector back to a drivelab :class:`AgentState`.

    Wheel angular speeds are clamped to ≥ 0 to handle any residual numerical
    undershoot (vehicle_dynamics_std enforces this in its own ODE evaluation,
    but the integrator may produce a marginally negative value between steps).
    """
    v = float(cr[3])
    beta = float(cr[6])
    return AgentState(
        x=float(cr[0]),
        y=float(cr[1]),
        theta=float(cr[4]),
        vx=v * math.cos(beta),
        vy=v * math.sin(beta),
        yaw_rate=float(cr[5]),
        steer_angle=float(cr[2]),
        omega_f=max(0.0, float(cr[7])),
        omega_r=max(0.0, float(cr[8])),
    )
