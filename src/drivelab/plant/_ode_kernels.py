"""Numba-compiled ODE kernel for the dynamic bicycle (Pacejka) model.

Replaces the CommonRoad ``vehicle_dynamics_st`` call with a pure-numba
implementation so that the entire RK4 integration loop can run as a
single compiled native function.

State layout (drivelab canonical, 9 elements)::

    [0]=x  [1]=y  [2]=theta  [3]=vx  [4]=vy  [5]=yaw_rate
    [6]=steer_angle  [7]=omega_f  [8]=omega_r

Action layout (2 elements)::

    [0]=target_delta (rad)   [1]=ax (m/s²)
"""

import math

import numba
import numpy as np

_G = 9.81  # m/s²
_MIN_DYNAMIC_SPEED = 0.1  # m/s — below this, fall back to kinematic model


# ---------------------------------------------------------------------------
# Dynamic single-track (Pacejka) ODE
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _st_ode(
    state: np.ndarray,
    action: np.ndarray,
    mu: float,
    C_Sf: float,  # noqa: N803
    C_Sr: float,  # noqa: N803
    lf: float,
    lr: float,
    h_cg: float,
    m: float,
    I_z: float,  # noqa: N803
    dt_steer: float,
    max_steer: float,
) -> np.ndarray:
    """Dynamic single-track ODE — reference point: CoG.

    Equivalent to CommonRoad ``vehicle_dynamics_st`` with constraint
    helpers inlined and the pre-clipped action passed directly.
    """
    theta = state[2]
    vx = state[3]
    vy = state[4]
    r = state[5]
    delta = state[6]

    target_delta = action[0]
    ax = action[1]

    l_wb = lf + lr

    # Steering-rate actuator
    delta_dot = (target_delta - delta) / dt_steer if dt_steer > 0.0 else (target_delta - delta)
    if (delta <= -max_steer and delta_dot <= 0.0) or (delta >= max_steer and delta_dot >= 0.0):
        delta_dot = 0.0

    # Speed and body-slip angle
    v = math.sqrt(vx * vx + vy * vy)
    beta = math.atan2(vy, vx) if v > 1e-9 else 0.0

    if v < _MIN_DYNAMIC_SPEED:
        # ---- kinematic fallback (CoM reference) ----
        # beta_kin is used for position/heading kinematics (matches vehicle_dynamics_ks_cog).
        # The state slip angle beta (= atan2(vy, vx)) is used for dd_psi and the
        # (v, beta) → (vx, vy) conversion, matching CommonRoad's use of x[6] there.
        beta_kin = math.atan(math.tan(delta) * lr / l_wb)
        dx = v * math.cos(beta_kin + theta)
        dy = v * math.sin(beta_kin + theta)
        dv = ax
        dpsi_kin = v * math.cos(beta_kin) * math.tan(delta) / l_wb

        cos_d2 = math.cos(delta) ** 2
        tan_d = math.tan(delta)
        denom = cos_d2 * (1.0 + (tan_d * lr / l_wb) ** 2)
        d_beta = (lr * delta_dot) / (l_wb * denom) if denom != 0.0 else 0.0
        # dd_psi uses state beta (x[6] in CommonRoad), not beta_kin
        dd_psi = (1.0 / l_wb) * (
            ax * math.cos(beta) * tan_d
            - v * math.sin(beta) * d_beta * tan_d
            + v * math.cos(beta) * delta_dot / cos_d2
        )

        # Convert (v, beta) derivs back to body-frame vx, vy using state beta
        cos_b = math.cos(beta)
        sin_b = math.sin(beta)
        dvx = dv * cos_b - v * sin_b * d_beta
        dvy = dv * sin_b + v * cos_b * d_beta

        out = np.empty(9)
        out[0] = dx
        out[1] = dy
        out[2] = dpsi_kin
        out[3] = dvx
        out[4] = dvy
        out[5] = dd_psi
        out[6] = delta_dot
        out[7] = 0.0
        out[8] = 0.0
        return out

    # ---- dynamic model ----
    # CR: f[0] = x[3]*cos(x[6]+x[4])  →  v*cos(beta+theta)
    dx = v * math.cos(beta + theta)
    # CR: f[1] = x[3]*sin(x[6]+x[4])  →  v*sin(beta+theta)
    dy = v * math.sin(beta + theta)
    # CR: f[3] = u[1]  →  ax
    dv = ax

    # Normal-load factors: rear axle loses load under acceleration, front gains.
    # Appear in both the yaw-rate (dd_psi) and slip-angle (d_beta) equations.
    # rear_load = g*lr - ax*h_cg  (rear normal load, proportional)
    # front_load = g*lf + ax*h_cg (front normal load, proportional)
    rear_load = _G * lr - ax * h_cg
    front_load = _G * lf + ax * h_cg

    # CR: f[5] = -mu*m/(x[3]*I*(lr+lf)) * (lf²*C_Sf*(g*lr-u[1]*h) + lr²*C_Sr*(g*lf+u[1]*h)) * x[5]
    #          + mu*m/(I*(lr+lf)) * (lr*C_Sr*(g*lf+u[1]*h) - lf*C_Sf*(g*lr-u[1]*h)) * x[6]
    #          + mu*m/(I*(lr+lf)) * lf*C_Sf*(g*lr-u[1]*h) * x[2]
    dd_psi = (
        -mu * m / (v * I_z * l_wb) * (lf * lf * C_Sf * rear_load + lr * lr * C_Sr * front_load) * r
        + mu * m / (I_z * l_wb) * (lr * C_Sr * front_load - lf * C_Sf * rear_load) * beta
        + mu * m / (I_z * l_wb) * lf * C_Sf * rear_load * delta
    )

    # CR: f[6] = (mu/(x[3]²*(lr+lf)) * (C_Sr*(g*lf+u[1]*h)*lr - C_Sf*(g*lr-u[1]*h)*lf) - 1) * x[5]
    #          - mu/(x[3]*(lr+lf)) * (C_Sr*(g*lf+u[1]*h) + C_Sf*(g*lr-u[1]*h)) * x[6]
    #          + mu/(x[3]*(lr+lf)) * C_Sf*(g*lr-u[1]*h) * x[2]
    d_beta = (
        (mu / (v * v * l_wb) * (C_Sr * front_load * lr - C_Sf * rear_load * lf) - 1.0) * r
        - mu / (v * l_wb) * (C_Sr * front_load + C_Sf * rear_load) * beta
        + mu / (v * l_wb) * C_Sf * rear_load * delta
    )

    # Convert (v, beta) derivs back to body-frame vx, vy
    cos_b = math.cos(beta)
    sin_b = math.sin(beta)
    dvx = dv * cos_b - v * sin_b * d_beta
    dvy = dv * sin_b + v * cos_b * d_beta

    out = np.empty(9)
    out[0] = dx
    out[1] = dy
    out[2] = r  # dtheta = yaw_rate
    out[3] = dvx
    out[4] = dvy
    out[5] = dd_psi
    out[6] = delta_dot
    out[7] = 0.0
    out[8] = 0.0
    return out


@numba.njit(cache=True)
def st_rk4_step(
    state: np.ndarray,
    action: np.ndarray,
    dt: float,
    mu: float,
    C_Sf: float,  # noqa: N803
    C_Sr: float,  # noqa: N803
    lf: float,
    lr: float,
    h_cg: float,
    m: float,
    I_z: float,  # noqa: N803
    dt_steer: float,
    max_steer: float,
) -> np.ndarray:
    """RK4 integration of the dynamic single-track model over one timestep."""
    args = (mu, C_Sf, C_Sr, lf, lr, h_cg, m, I_z, dt_steer, max_steer)
    k1 = _st_ode(state, action, *args)
    k2 = _st_ode(state + (dt * 0.5) * k1, action, *args)
    k3 = _st_ode(state + (dt * 0.5) * k2, action, *args)
    k4 = _st_ode(state + dt * k3, action, *args)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
