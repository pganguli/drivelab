"""Abstract base class for all vehicle plants.

ODE-based plants implement :meth:`_ode` as a pure function (no side effects)
and delegate integration to the injected
:class:`~drivelab.plant.integrator.BaseIntegrator`.  Simulator-backed plants
(e.g. MuJoCo) override :meth:`step` directly; in those cases the integrator
argument is ignored.

Pure-function constraint
------------------------
The ``_ode`` method *must* be a pure function:

* No reads or writes to ``self`` state.
* No global variables.
* Same input always produces the same output.

This constraint is enforced so that the physics kernel can be ported to JAX
(``jnp`` replaces ``np``, ``jax.jit`` replaces the integrator) without
refactoring.
"""

from abc import ABC, abstractmethod

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.plant.integrator import BaseIntegrator, SciPyIntegrator
from drivelab.types import AgentState, VehicleParams


class BasePlant(ABC):
    """Abstract base class for vehicle plant dynamics.

    Subclasses must implement:

    * :attr:`action_space`   — Gymnasium action space.
    * :meth:`reset`          — sample a valid initial state.
    * :meth:`_ode`           — pure ODE function (ODE-based plants only).

    Args:
        params:     Vehicle physical parameters.
        integrator: ODE integrator.  Defaults to
                    :class:`~drivelab.plant.integrator.SciPyIntegrator`.
    """

    def __init__(
        self,
        params: VehicleParams,
        integrator: BaseIntegrator | None = None,
    ) -> None:
        """Store params and integrator; validate types."""
        if not isinstance(params, VehicleParams):
            raise TypeError(
                f"params must be a VehicleParams instance, got {type(params)}"
            )
        self.params = params
        self.integrator: BaseIntegrator = integrator or SciPyIntegrator()

    @property
    @abstractmethod
    def action_space(self) -> gym.spaces.Box:
        """Gymnasium action space for this plant."""

    @property
    def state_space(self) -> gym.spaces.Box:
        """Gymnasium observation space corresponding to the raw state array.

        Returns a Box with shape ``(9,)`` matching the canonical :class:`AgentState`
        layout.  Individual sensors define their own richer observation spaces.
        """
        low = np.full(AgentState.STATE_DIM, -np.inf, dtype=np.float32)
        high = np.full(AgentState.STATE_DIM, np.inf, dtype=np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    @staticmethod
    def _make_action_space(params: VehicleParams) -> gym.spaces.Box:
        """Return the standard ``[target_delta, ax]`` action space for a plant.

        Args:
            params: Vehicle parameters providing steer/accel limits.

        Returns:
            Box action space with ``low=[-max_steer, -max_decel]``
            and ``high=[max_steer, max_accel]``.
        """
        return gym.spaces.Box(
            low=np.array([-params.max_steer, -params.max_decel], dtype=np.float32),
            high=np.array([params.max_steer, params.max_accel], dtype=np.float32),
            dtype=np.float32,
        )

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> AgentState:
        """Sample a valid initial state using ``rng``.

        Args:
            rng: Independent random generator for this plant instance.

        Returns:
            A new :class:`AgentState` with all fields initialised.
        """

    def step(self, state: AgentState, action: np.ndarray, dt: float) -> AgentState:
        """Advance the plant by one timestep ``dt``.

        ODE-based plants: calls :meth:`_ode` through the injected integrator.
        Simulator-backed plants: override this method entirely; :meth:`_ode` is unused.

        Args:
            state:  Current agent state.
            action: Control input clipped to :attr:`action_space` bounds.
            dt:     Timestep in seconds.

        Returns:
            Next :class:`AgentState` after applying the ODE over ``dt``.

        Raises:
            ValueError: If ``dt`` is non-positive.
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        s_arr = state.to_array()
        s_next = self.integrator.step(self._ode, s_arr, action, dt)
        return AgentState.from_array(s_next)

    def _ode(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Return ``dstate/dt`` as a pure function (ODE-based plants only).

        This method **must** have no side effects.  The same inputs must always
        produce the same output.  Simulator-backed plants that override
        :meth:`step` directly do not need to implement this.

        Args:
            state:  State vector of shape ``(9,)``.
            action: Control input vector.

        Returns:
            Time derivative of the state, shape ``(9,)``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _ode. "
            "Simulator-backed plants should override step() instead."
        )
