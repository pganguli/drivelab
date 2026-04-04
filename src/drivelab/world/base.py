"""Abstract map interface and world-state snapshot.

:class:`BaseMap` is the abstract base for all map backends.
:class:`WorldState` is an immutable snapshot of the simulation world at one
timestep, passed to sensors so they can query map geometry and neighbouring agents.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from drivelab.types import AgentState, Waypoints


class BaseMap(ABC):
    """Abstract interface for simulation maps.

    Concrete subclasses must populate :attr:`resolution`, :attr:`origin`,
    :attr:`occupancy`, and :attr:`edt` during :meth:`load`, and implement
    the coordinate-conversion helpers.

    Attributes:
        resolution: Metres per pixel.
        origin:     ``[x, y, theta]`` of the bottom-left pixel in world frame.
        occupancy:  Boolean array ``(H, W)`` — ``True`` = occupied.
        edt:        Float array ``(H, W)`` — Euclidean distance to nearest wall
                    in metres, precomputed at load time.
    """

    resolution: float
    origin: NDArray[np.float64]       # shape (3,): [x, y, theta_origin]
    occupancy: NDArray[np.bool_]      # (H, W)
    edt: NDArray[np.float64]          # (H, W) — distance to nearest wall in metres
    edt_px: NDArray[np.float32]       # (H, W) — distance to nearest wall in pixels

    @abstractmethod
    def load(self, source: str) -> None:
        """Load map data from a file path.

        Args:
            source: Path to the map definition file (e.g. a YAML path).

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError:        If the file contains invalid map data.
        """

    @abstractmethod
    def world_to_map(self, x: float, y: float) -> tuple:
        """Convert world coordinates (m) to pixel indices ``(row, col)``.

        Row 0 is the *top* of the array.  Coordinates outside the map bounds
        are clamped to valid indices.

        Args:
            x: World x-coordinate in metres.
            y: World y-coordinate in metres.

        Returns:
            ``(row, col)`` integer pixel indices.
        """

    @abstractmethod
    def map_to_world(self, row: int, col: int) -> tuple:
        """Convert pixel indices ``(row, col)`` to world coordinates (m).

        Args:
            row: Pixel row index (0 = top of array).
            col: Pixel column index.

        Returns:
            ``(x, y)`` world coordinates in metres.
        """

    @abstractmethod
    def start_poses(self) -> list:
        """Return valid spawn poses as a list of ``[x, y, theta]`` arrays.

        Returns:
            List of :class:`numpy.ndarray` of shape ``(3,)`` each.
        """

    @abstractmethod
    def as_rgb(self) -> np.ndarray:
        """Return the occupancy grid as an RGB image for rendering.

        Free cells are white; occupied cells are black.

        Returns:
            Uint8 RGB array of shape ``(H, W, 3)``.
        """

    def clearance_at_batch(self, pts: np.ndarray) -> np.ndarray:
        """Return EDT values (metres to nearest wall) for a batch of world positions.

        Default implementation loops over :meth:`clearance_at`; subclasses
        should override with a vectorised implementation.

        Args:
            pts: Array of shape ``(N, 2)`` containing ``(x, y)`` world coords.

        Returns:
            Array of shape ``(N,)`` with distances in metres.
        """
        return np.array([self.clearance_at(float(x), float(y)) for x, y in pts])

    def clearance_at(self, x: float, y: float) -> float:
        """Return the EDT value (metres to nearest wall) at world position ``(x, y)``.

        Args:
            x: World x-coordinate in metres.
            y: World y-coordinate in metres.

        Returns:
            Distance to the nearest wall in metres.  Returns ``0.0`` when the
            position is outside the map bounds.
        """
        row, col = self.world_to_map(x, y)
        h, w = self.edt.shape
        if 0 <= row < h and 0 <= col < w:
            return float(self.edt[row, col])
        return 0.0


@dataclass
class WorldState:
    """Immutable snapshot of the simulation world at a single timestep.

    Sensors receive a :class:`WorldState`.  Plants receive only their own
    :class:`AgentState`.

    Args:
        world_map:    The active map instance implementing :class:`BaseMap`.
        agent_states: All agent states ordered by agent index.
        waypoints:    Shared waypoints, or ``None`` for waypoint-free tasks.
        step:         Current simulation step index (starts at 0).
        dt:           Simulation timestep in seconds.
    """

    world_map: BaseMap
    agent_states: list[AgentState]
    waypoints: Waypoints | None
    step: int
    dt: float

    def agent(self, idx: int) -> AgentState:
        """Return the :class:`AgentState` for agent ``idx``.

        Args:
            idx: Zero-based agent index.

        Returns:
            The requested :class:`AgentState`.

        Raises:
            IndexError: If ``idx`` is out of range.
        """
        if not (0 <= idx < len(self.agent_states)):
            raise IndexError(f"Agent index {idx} out of range [0, {len(self.agent_states)})")
        return self.agent_states[idx]
