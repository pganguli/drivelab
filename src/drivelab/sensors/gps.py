"""GPS sensor with position noise, drift, multipath, and dropout.

Models a consumer-grade GNSS receiver producing 2-D world-frame position
estimates.  Perfect observations are the true world-frame ``(x, y)``
coordinates, corrupted by the noise pipeline.

Observation keys:

* ``"x"``     — world-frame x-coordinate (m).
* ``"y"``     — world-frame y-coordinate (m).
* ``"speed"`` — ground speed (m/s, from state, not from position diff).
* ``"valid"`` — ``1.0`` if the fix is valid, ``0.0`` if dropped.

The ``"valid"`` key is ``1.0`` by default.  Use a
:class:`~drivelab.sensors.noise.dropout.Dropout` filter on ``"valid"``
(or ``"x"`` / ``"y"``) to simulate fix loss.
"""

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.sensors.base import BaseSensor
from drivelab.types import AgentState
from drivelab.world.base import WorldState


class GPSSensor(BaseSensor):
    """Consumer-grade GPS/GNSS position sensor.

    Args:
        noise_pipeline: Ordered noise filters (default empty = perfect).
    """

    name = "gps"

    def __init__(self, noise_pipeline: list | None = None) -> None:
        """Initialise the GPS sensor."""
        super().__init__(noise_pipeline)

    @property
    def observation_space(self) -> gym.spaces.Box:
        """Return Box space of shape ``(4,)``: ``[x, y, speed, valid]``.

        ``valid`` is ``1.0`` for a live fix and ``0.0`` if dropped by a
        :class:`~drivelab.sensors.noise.dropout.Dropout` filter.

        Returns:
            :class:`gymnasium.spaces.Box` with float32 values.
        """
        return gym.spaces.Box(
            low=np.array([-np.inf, -np.inf, 0.0, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.inf, np.inf, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _to_array(self, obs: dict) -> np.ndarray:
        """Pack ``"x"``, ``"y"``, ``"speed"``, ``"valid"`` into a flat array.

        Args:
            obs: Dict with keys ``"x"``, ``"y"``, ``"speed"``, ``"valid"``.

        Returns:
            Shape ``(4,)`` float32 array ``[x, y, speed, valid]``.
        """
        return np.array(
            [obs["x"], obs["y"], obs["speed"], float(obs["valid"])],
            dtype=np.float32,
        )

    def observe_perfect(
        self,
        state: AgentState,
        world: WorldState,
    ) -> dict:
        """Return noiseless GPS reading (true world position).

        Args:
            state: Current agent state.
            world: Unused (present for interface uniformity).

        Returns:
            ``{"x": float32, "y": float32, "speed": float32, "valid": 1}``.
        """
        _ = world  # intentionally unused
        return {
            "x": np.float32(state.x),
            "y": np.float32(state.y),
            "speed": np.float32(state.speed),
            "valid": 1,
        }
