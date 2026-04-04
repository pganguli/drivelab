"""Abstract base class for collision detectors.

Two physically distinct sub-problems are handled by every implementation:

1. **Agent vs. map boundary** — answered by :meth:`agent_vs_boundary` and
   quantified by :meth:`clearance`.
2. **Agent vs. agent** — answered by :meth:`agent_vs_agent_matrix`.

The primary implementation is
:class:`~drivelab.collision.edt_sat.EDTSATCollisionDetector`
(EDT boundary + SAT/OBB agent-vs-agent).
"""

from abc import ABC, abstractmethod

import numpy as np

from drivelab.types import AgentState
from drivelab.world.base import BaseMap


class BaseCollisionDetector(ABC):
    """Abstract collision detector.

    Concrete subclasses must implement :meth:`load_map`, :meth:`clearance`,
    :meth:`agent_vs_boundary`, and :meth:`agent_vs_agent_matrix`.
    """

    @abstractmethod
    def load_map(self, world_map: BaseMap) -> None:
        """Load and preprocess map data needed for collision queries.

        Should be called at :meth:`~drivelab.envs.base_env.ModularEnv.reset`.
        May cache precomputed data (e.g. EDT array reference).

        Args:
            world_map: The active map instance.
        """

    @abstractmethod
    def clearance(self, state: AgentState) -> float:
        """Return the clearance (metres) between the vehicle and the nearest wall.

        * Positive → vehicle is clear of walls.
        * Zero     → vehicle is just touching a wall.
        * Negative → vehicle is partially inside a wall (collision).

        Args:
            state: Current agent state.

        Returns:
            Signed clearance in metres.
        """

    @abstractmethod
    def agent_vs_boundary(self, state: AgentState) -> bool:
        """Return ``True`` if the agent is colliding with the map boundary.

        Equivalent to ``clearance(state) < 0``, but may be implemented more
        efficiently (e.g. using a pre-thresholded binary mask).

        Args:
            state: Current agent state.

        Returns:
            ``True`` if in collision with the boundary.
        """

    @abstractmethod
    def agent_vs_agent_matrix(self, states: list) -> np.ndarray:
        """Return a symmetric boolean collision matrix for N agents.

        Uses the bounding-box dimensions stored on the detector instance.

        Args:
            states: List of :class:`~drivelab.types.AgentState` for all agents.

        Returns:
            Boolean array of shape ``(N, N)``.  Entry ``[i, j]`` is ``True``
            if agents ``i`` and ``j`` are in collision.  Diagonal is ``False``.
        """
