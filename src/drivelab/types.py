"""Canonical data structures shared across the entire drivelab codebase.

Every plant, sensor, reward, collision detector, and renderer uses exactly
these types.  There is no component-specific branching on state layout.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True, slots=True)
class AgentState:
    """Full kinematic and dynamic state of a single agent.

    Canonical array layout (fixed indices — never change):

    .. code-block::

        [0]=x  [1]=y  [2]=theta  [3]=vx  [4]=vy  [5]=yaw_rate
        [6]=steer_angle  [7]=omega_f  [8]=omega_r

    All integrators reference state indices by their canonical positions.
    No plant-specific index remapping anywhere.
    """

    STATE_DIM: ClassVar[int] = 9

    x: float  # m, world frame
    y: float  # m, world frame
    theta: float  # rad, heading angle (yaw), world frame
    vx: float  # m/s, longitudinal velocity in body frame
    vy: float  # m/s, lateral velocity in body frame
    yaw_rate: float  # rad/s, yaw rate (r in vehicle dynamics literature)
    steer_angle: float  # rad, actual front wheel steering angle
    # omega_f/r default to 0.0: kinematic models don't track wheel spin;
    # only the Pacejka dynamic model uses them. Defaulting avoids forced construction for simpler
    # plants.
    omega_f: float = 0.0  # rad/s, front wheel angular velocity
    omega_r: float = 0.0  # rad/s, rear wheel angular velocity

    @property
    def speed(self) -> float:
        """Return the scalar ground speed (m/s) in the body frame."""
        return float(np.sqrt(self.vx**2 + self.vy**2))

    def to_array(self) -> np.ndarray:
        """Convert to a 1-D NumPy array of shape ``(9,)`` using the canonical layout.

        Returns:
            Float64 array ``[x, y, theta, vx, vy, yaw_rate, steer_angle, omega_f, omega_r]``.
        """
        return np.array(
            [
                self.x,
                self.y,
                self.theta,
                self.vx,
                self.vy,
                self.yaw_rate,
                self.steer_angle,
                self.omega_f,
                self.omega_r,
            ],
            dtype=np.float64,
        )

    def fill_array(self, buf: np.ndarray) -> None:
        """Write state into a pre-allocated buffer of shape ``(9,)`` (no allocation).

        Args:
            buf: Float64 array of shape ``(9,)`` to fill in-place.
        """
        buf[0] = self.x
        buf[1] = self.y
        buf[2] = self.theta
        buf[3] = self.vx
        buf[4] = self.vy
        buf[5] = self.yaw_rate
        buf[6] = self.steer_angle
        buf[7] = self.omega_f
        buf[8] = self.omega_r

    @staticmethod
    def from_array(arr: np.ndarray) -> "AgentState":
        """Create an :class:`AgentState` from a 1-D NumPy array of shape ``(9,)``.

        Args:
            arr: State array following the canonical layout.

        Returns:
            A new :class:`AgentState` instance.

        Raises:
            ValueError: If ``arr.shape != (9,)``.
        """
        if arr.shape != (AgentState.STATE_DIM,):
            raise ValueError(
                f"Expected state array of shape ({AgentState.STATE_DIM},), got {arr.shape}"
            )
        return AgentState._from_array_unchecked(arr)

    @staticmethod
    def _from_array_unchecked(arr: np.ndarray) -> "AgentState":
        """Create an :class:`AgentState` from a trusted ``(9,)`` array (no shape check).

        For internal use by plants after a Numba kernel step; the kernel always
        produces a ``(9,)`` output so the check is redundant overhead.
        """
        return AgentState(
            x=float(arr[0]),
            y=float(arr[1]),
            theta=float(arr[2]),
            vx=float(arr[3]),
            vy=float(arr[4]),
            yaw_rate=float(arr[5]),
            steer_angle=float(arr[6]),
            omega_f=float(arr[7]),
            omega_r=float(arr[8]),
        )


@dataclass
class VehicleParams:
    """Physical parameters for a vehicle platform.

    All plants and tire models read parameters exclusively from this dataclass.
    Parameters are loaded from a YAML file via :func:`drivelab.utils.config.load_vehicle_params`
    and must never be hardcoded in plant logic.
    """

    # --- Inertia ----------------------------------------------------------
    m: float  # kg, total mass
    iz: float  # kg·m², yaw moment of inertia
    h_cg: float  # m, height of centre of gravity above ground

    # --- Geometry ---------------------------------------------------------
    lf: float  # m, distance from CG to front axle
    lr: float  # m, distance from CG to rear axle

    # --- Pacejka Magic Formula (simplified: same B, C, D for both axles) --
    b: float  # stiffness factor
    c: float  # shape factor
    d: float  # peak friction coefficient (= μ)

    # --- Actuator limits --------------------------------------------------
    max_steer: float  # rad, maximum steering angle (symmetric)
    max_accel: float  # m/s², maximum longitudinal acceleration
    max_decel: float  # m/s², maximum braking deceleration (positive value)

    # --- Wheel ------------------------------------------------------------
    wheel_radius: float  # m

    # --- Aerodynamics (0.0 unless explicitly needed) --------
    drag_coeff: float = 0.0  # N/(m/s)²

    # --- Steering actuator dynamics ---------------------------------------
    dt_steer: float = 0.1  # s, first-order steering time constant (0 = instantaneous)

    def __post_init__(self) -> None:
        """Validate parameter values after construction.

        Raises:
            ValueError: If any parameter has an invalid value.
        """
        if self.m <= 0:
            raise ValueError(f"Mass must be positive, got {self.m}")
        if self.iz <= 0:
            raise ValueError(f"Yaw inertia (iz) must be positive, got {self.iz}")
        if self.h_cg < 0:
            raise ValueError(f"CG height must be non-negative, got {self.h_cg}")
        if self.lf <= 0 or self.lr <= 0:
            raise ValueError(
                f"Axle distances lf and lr must be positive, got lf={self.lf}, lr={self.lr}"
            )
        if self.max_steer <= 0:
            raise ValueError(f"max_steer must be positive, got {self.max_steer}")
        if self.max_accel <= 0:
            raise ValueError(f"max_accel must be positive, got {self.max_accel}")
        if self.max_decel <= 0:
            raise ValueError(f"max_decel must be positive, got {self.max_decel}")
        if self.wheel_radius <= 0:
            raise ValueError(f"wheel_radius must be positive, got {self.wheel_radius}")
        if self.drag_coeff < 0:
            raise ValueError(f"drag_coeff must be non-negative, got {self.drag_coeff}")
        if self.dt_steer < 0:
            raise ValueError(f"dt_steer must be non-negative, got {self.dt_steer}")

    @property
    def wheelbase(self) -> float:
        """Return the wheelbase L = lf + lr (m)."""
        return self.lf + self.lr


@dataclass
class Waypoints:
    """A sequence of waypoints stored as a 2-D NumPy array.

    Args:
        data:    Array of shape ``(N, K)`` where N is the number of waypoints
                 and K is the number of columns.
        columns: Column names, e.g. ``["x", "y", "s", "kappa", "v_ref"]``.
    """

    data: np.ndarray  # shape (N, K)
    columns: list[str]

    def __post_init__(self) -> None:
        """Validate consistency between data shape and column names.

        Raises:
            ValueError: If data is not 2-D or the column count doesn't match.
        """
        if self.data.ndim != 2:
            raise ValueError(f"Waypoints.data must be 2-D, got shape {self.data.shape}")
        if len(self.columns) != self.data.shape[1]:
            raise ValueError(
                f"Column count mismatch: data has {self.data.shape[1]} columns "
                f"but {len(self.columns)} column names were provided."
            )

    def col(self, name: str) -> np.ndarray:
        """Return the column with the given name as a 1-D array.

        Args:
            name: Column name to retrieve.

        Returns:
            1-D array of length N.

        Raises:
            KeyError: If ``name`` is not a known column.
        """
        if name not in self.columns:
            raise KeyError(f"Column '{name}' not found. Available: {self.columns}")
        return self.data[:, self.columns.index(name)]


@dataclass(frozen=True)
class WaypointInfo:
    """Per-step waypoint tracking information produced by :class:`~drivelab.utils.waypoint_utils.WaypointProvider`.

    Args:
        index:          Index of the nearest waypoint.
        cte:            Signed cross-track error in metres (positive = left of path).
        heading_error:  Signed heading error in radians.
        progress:       Arc-length progress along the track (m).
        delta_progress: Progress gained since the last step (m).
        lookahead:      World-frame ``[x, y]`` of the look-ahead point.
    """  # noqa: E501

    index: int
    cte: float
    heading_error: float
    progress: float
    delta_progress: float
    lookahead: np.ndarray  # shape (2,): [x, y]
