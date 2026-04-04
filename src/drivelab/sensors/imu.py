"""Inertial Measurement Unit (IMU) sensor.

Models a 6-DOF IMU (3-axis accelerometer + 3-axis gyroscope) for a 2-D
vehicle simulation:

* **Accelerometer** — reports specific force in the body frame including
  centripetal acceleration and gravity.
* **Gyroscope**     — reports angular velocity around the vertical (z) axis.

This is a *simplified* 2-D model.  The z-axis accelerometer sees gravity
(9.81 m/s²) and the x/y channels carry centripetal acceleration.  A full
3-D model requires the plant to expose its state derivatives, which is deferred.

Noise model
-----------
Supports the full noise pipeline.  Recommended filters:

* :class:`~drivelab.sensors.noise.bias_drift.BiasDrift` on ``"accel"`` and ``"gyro"``
* :class:`~drivelab.sensors.noise.gaussian.GaussianNoise` on ``"accel"`` and ``"gyro"``
"""

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.sensors.base import BaseSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState

_G = 9.81  # m/s², gravitational acceleration


class IMUSensor(BaseSensor):
    """Simplified 6-DOF IMU for 2-D vehicle simulation.

    Observation keys:

    * ``"accel"`` — body-frame specific force ``[ax, ay, az]`` in m/s².
      ``az`` is always ``+g``.
    * ``"gyro"``  — body-frame angular velocity ``[p, q, r]`` in rad/s.
      Only ``r`` (yaw rate) is non-zero for planar motion.

    Args:
        noise_pipeline: Ordered noise filters (default empty = perfect).
    """

    name = "imu"

    def __init__(self, noise_pipeline: list | None = None) -> None:
        """Initialise the IMU sensor."""
        super().__init__(noise_pipeline)

    @property
    def observation_space(self) -> gym.spaces.Box:
        """Return Box space of shape ``(6,)``: ``[ax, ay, az, p, q, r]``.

        The first three elements are body-frame specific force (m/s²);
        the last three are body-frame angular velocity (rad/s).

        Returns:
            :class:`gymnasium.spaces.Box` with unbounded float32 values.
        """
        return gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)

    def _to_array(self, obs: dict) -> np.ndarray:
        """Concatenate ``"accel"`` and ``"gyro"`` into a single flat array.

        Args:
            obs: Dict with keys ``"accel"`` (shape ``(3,)``) and
                 ``"gyro"`` (shape ``(3,)``).

        Returns:
            Shape ``(6,)`` float32 array ``[ax, ay, az, p, q, r]``.
        """
        return np.concatenate([obs["accel"], obs["gyro"]]).astype(np.float32)

    def observe_perfect(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return noiseless IMU readings derived from vehicle state.

        Centripetal acceleration ``a_y ~= -v_x * r`` is included as the dominant
        lateral specific force in steady-state cornering.

        Args:
            state: Current agent state.
            world: Unused (present for interface uniformity).

        Returns:
            ``{"accel": ndarray(3,), "gyro": ndarray(3,)}`` in m/s² and rad/s.
        """
        _ = world  # intentionally unused
        # Body-frame specific force (longitudinal and centripetal)
        ax_body = 0.0  # no derivative available; approx zero
        ay_body = -state.vx * state.yaw_rate  # centripetal specific force
        az_body = _G  # gravity

        accel = np.array([ax_body, ay_body, az_body], dtype=np.float32)
        gyro = np.array([0.0, 0.0, state.yaw_rate], dtype=np.float32)
        return {"accel": accel, "gyro": gyro}
