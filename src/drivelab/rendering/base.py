"""Abstract base classes for renderers and render overlays.

Three render modes are supported:

* ``"online"``  — live Rerun viewer, spawned automatically.
* ``"offline"`` — offline ``.rrd`` recording for later replay.
* ``None``      — headless training via :class:`~drivelab.rendering.null_renderer.NullRenderer`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from drivelab.types import AgentState
from drivelab.world.base import BaseMap


@dataclass
class EnvState:
    """Snapshot of the environment for rendering.

    This dataclass carries everything a renderer needs to visualise one step.

    Args:
        world_map:     Active map instance.
        agent_states:  All agent states, ordered by agent index.
        observations:  Per-agent observation dicts keyed by sensor name.
        step:          Current simulation step index.
        last_reward:   Scalar reward from the most recent :meth:`step` call.
        clearance:     Clearance (m) of the ego agent from the nearest wall.
    """

    world_map: BaseMap
    agent_states: list          # list[AgentState]
    observations: list          # list[dict]
    step: int
    last_reward: float
    clearance: float

    def ego_state(self) -> AgentState:
        """Return the state of the first (ego) agent.

        Returns:
            :class:`~drivelab.types.AgentState` for agent 0.

        Raises:
            IndexError: If there are no agents.
        """
        if not self.agent_states:
            raise IndexError("No agents in EnvState.")
        return self.agent_states[0]



def lidar_to_xy(
    ranges: np.ndarray,
    state: AgentState,
    angles: np.ndarray,
) -> np.ndarray:
    """Convert LiDAR range readings to 2-D world-frame point cloud.

    Args:
        ranges: Range values in metres, shape ``(N,)``.
        state:  Agent state providing pose.
        angles: Scan angles in radians relative to vehicle heading, shape ``(N,)``.

    Returns:
        World-frame points of shape ``(N, 2)``.
    """
    heading = state.theta + angles
    xs = state.x + ranges * np.cos(heading)
    ys = state.y + ranges * np.sin(heading)
    return np.stack([xs, ys], axis=-1)


class BaseRenderer(ABC):
    """Abstract base class for environment renderers.

    All renderers expose a :meth:`render` method that accepts an
    :class:`EnvState` and a :meth:`close` method for cleanup.
    """

    @abstractmethod
    def render(self, env_state: EnvState) -> None:
        """Render the current environment state.

        Args:
            env_state: Snapshot of the environment to visualise.
        """

    @abstractmethod
    def close(self) -> None:
        """Release any resources held by the renderer (windows, files, etc.)."""


