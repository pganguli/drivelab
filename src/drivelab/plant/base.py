"""Abstract base class for all vehicle plants.

drivelab plants are thin wrappers around external physics engines or
mathematical models.  Each plant exposes a Gymnasium action space and
implements two methods:

* :meth:`reset`  — return a stationary initial :class:`~drivelab.types.AgentState`.
* :meth:`step`   — advance the state by one control timestep ``dt``.

Physics (ODE, tire model, integration) live entirely inside the concrete
plant.  drivelab itself does not provide or inject any integrator.
"""

from abc import ABC, abstractmethod

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.types import AgentState


class BasePlant(ABC):
    """Abstract base class for vehicle plant dynamics.

    Subclasses must implement:

    * :attr:`action_space` — Gymnasium action space.
    * :meth:`reset`        — return a stationary initial state.
    * :meth:`step`         — advance by one timestep.
    """

    @property
    @abstractmethod
    def action_space(self) -> gym.spaces.Box:
        """Gymnasium action space for this plant."""

    @property
    def state_space(self) -> gym.spaces.Box:
        """Gymnasium observation space corresponding to the raw state array.

        Returns a Box with shape ``(9,)`` matching the canonical
        :class:`~drivelab.types.AgentState` layout.
        """
        low = np.full(AgentState.STATE_DIM, -np.inf, dtype=np.float32)
        high = np.full(AgentState.STATE_DIM, np.inf, dtype=np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> AgentState:
        """Return a stationary initial state.

        The environment will override x, y, theta with a map start pose after
        this call returns.  The plant only needs to initialise dynamic state
        (velocities, wheel speeds, etc.).

        Args:
            rng: Random generator for this plant instance.

        Returns:
            A new :class:`~drivelab.types.AgentState` at rest.
        """

    @abstractmethod
    def step(self, state: AgentState, action: np.ndarray, dt: float) -> AgentState:
        """Advance the plant by one control timestep.

        Args:
            state:  Current agent state.
            action: Control input within :attr:`action_space` bounds.
            dt:     Timestep in seconds (must be positive).

        Returns:
            Next :class:`~drivelab.types.AgentState`.

        Raises:
            ValueError: If ``dt`` is non-positive.
        """
