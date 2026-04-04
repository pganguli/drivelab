"""Single-agent Gymnasium environment: :class:`ModularEnv`.

Wires together plant, sensors, map, reward, collision detector, and renderer
into a Gymnasium 0.26+ ``Env``.  Every component is injected at construction
time — the env itself contains no physics or sensor logic.

Seeding strategy
----------------
A :class:`numpy.random.SeedSequence` with the integer seed is used at
:meth:`reset` to spawn three independent child generators:

1. ``plant_rng``   — passed to :meth:`~drivelab.plant.base.BasePlant.reset`.
2. ``sensor_rng``  — passed to :meth:`~drivelab.sensors.base.SensorSuite.reset`.
3. Reserved for future collision/reward stateful components.

This guarantees full reproducibility under ``VecEnv`` multiprocessing.
"""

import dataclasses
from typing import Any, ClassVar

import gymnasium as gym  # type: ignore[import-untyped]
import numpy as np

from drivelab.collision.base import BaseCollisionDetector
from drivelab.plant.base import BasePlant
from drivelab.rendering.base import BaseRenderer, EnvState
from drivelab.rendering.null_renderer import NullRenderer
from drivelab.reward.base import BaseReward
from drivelab.sensors.base import SensorSuite
from drivelab.types import AgentState
from drivelab.utils.seeding import spawn_rngs
from drivelab.world.base import BaseMap, WorldState


class ModularEnv(gym.Env):
    """Modular single-agent Gymnasium 0.26+ environment.

    Args:
        plant:             Vehicle plant (dynamics model).
        sensors:           :class:`~drivelab.sensors.base.SensorSuite` of all active sensors.
        world_map:         Loaded :class:`~drivelab.world.base.BaseMap`.
        reward:            :class:`~drivelab.reward.base.BaseReward` (or composite).
        collision:         :class:`~drivelab.collision.base.BaseCollisionDetector`.
        renderer:          :class:`~drivelab.rendering.base.BaseRenderer`
                           (``NullRenderer`` for headless training).
        waypoint_provider: Optional :class:`~drivelab.utils.waypoint_utils.WaypointProvider`.
        dt:                Simulation timestep in seconds (default ``0.01``).
        max_steps:         Maximum steps before truncation (default ``3000``).
        render_mode:       ``"human"`` or ``None``.

    Raises:
        TypeError:  If any injected component has the wrong type.
        ValueError: If ``dt`` or ``max_steps`` are invalid.
    """

    metadata: ClassVar[dict[str, list]] = {"render_modes": ["online", "offline", None]}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(
        self,
        plant: BasePlant,
        sensors: SensorSuite,
        world_map: BaseMap,
        reward: BaseReward,
        collision: BaseCollisionDetector,
        renderer: BaseRenderer | None = None,
        waypoint_provider: Any | None = None,
        dt: float = 0.01,
        max_steps: int = 3000,
        render_mode: str | None = None,
        sensor_every_n: int = 1,
    ) -> None:
        """Construct the modular environment."""
        super().__init__()
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {max_steps}")
        if render_mode not in (None, "online", "offline"):
            raise ValueError(
                f"render_mode must be 'online', 'offline', or None, got {render_mode!r}"
            )
        if sensor_every_n < 1:
            raise ValueError(f"sensor_every_n must be at least 1, got {sensor_every_n}")

        self.plant = plant
        self.sensors = sensors
        self.world_map = world_map
        self.reward_fn = reward
        self.collision = collision
        self.renderer: BaseRenderer = renderer or NullRenderer()
        self.waypoint_provider = waypoint_provider
        self.dt = dt
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.sensor_every_n = sensor_every_n

        # Spaces delegated to components
        self.observation_space = sensors.observation_space
        self.action_space = plant.action_space

        # Runtime state — initialised in reset()
        self._state: AgentState | None = None
        self._last_obs: dict[str, Any] = {}
        self._step: int = 0
        self._lap_count: int = 0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple:
        """Reset the environment and return the initial observation.

        Args:
            seed:    Integer seed for reproducibility.
            options: Optional dict.  Currently unused; reserved for future
                     options (e.g. start-pose override).

        Returns:
            ``(obs, info)`` per Gymnasium 0.26+ specification.
        """
        super().reset(seed=seed)
        _ = options  # reserved for future use

        plant_rng, sensor_rng, pose_rng = spawn_rngs(seed, 3)

        # Reset subsystems
        self.collision.load_map(self.world_map)
        self._state = self._apply_start_pose(self.plant.reset(plant_rng), pose_rng)
        self.sensors.reset(self.world_map, sensor_rng)
        if self.waypoint_provider is not None:
            self.waypoint_provider.reset(self._state)

        self._step = 0
        self._lap_count = 0

        info = self._build_info(collision=False)
        self.reward_fn.on_reset({}, info)

        world = self._world_state()
        obs = self.sensors.observe(self._state, world)
        self._last_obs = obs
        return obs, info

    def step(self, action: np.ndarray) -> tuple:
        """Apply an action and return the transition tuple.

        Args:
            action: Control input clipped to ``action_space`` bounds.

        Returns:
            ``(obs, reward, terminated, truncated, info)``
            per Gymnasium 0.26+ specification.

        Raises:
            RuntimeError: If :meth:`reset` has not been called first.
        """
        if self._state is None:
            raise RuntimeError("reset() must be called before step().")

        next_state = self.plant.step(self._state, action, self.dt)

        next_clearance = self.collision.clearance(next_state)
        coll = next_clearance <= 0.0
        if self._step % self.sensor_every_n == 0:
            world = self._world_state(next_state)
            obs = self.sensors.observe(next_state, world)
        else:
            obs = self._last_obs
        info = self._build_info(collision=coll, state=next_state, clearance=next_clearance)

        rew = self.reward_fn.compute(self._last_obs or {}, action, obs, info)
        terminated = bool(coll)
        truncated = self._step >= self.max_steps - 1

        self._state = next_state
        self._last_obs = obs
        self._step += 1

        if self.render_mode in ("online", "offline"):
            self.renderer.render(self._env_state(rew))

        return obs, float(rew), terminated, truncated, info

    def render(self) -> None:
        """Render the current frame when ``render_mode="human"``.

        For ``render_mode=None`` this is a no-op.
        """
        if self.render_mode in ("online", "offline") and self._state is not None:
            self.renderer.render(self._env_state(0.0))

    def close(self) -> None:
        """Release renderer resources."""
        self.renderer.close()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_start_pose(
        self,
        state: AgentState,
        rng: np.random.Generator,
    ) -> AgentState:
        """Move the initial state to a map start pose if available.

        Args:
            state: State from ``plant.reset()``.
            rng:   Random generator for start-pose selection (part of the
                   episode seeding chain).

        Returns:
            Updated :class:`AgentState` at a valid spawn location.
        """
        poses = self.world_map.start_poses()
        if not poses:
            return state
        pose = poses[int(rng.integers(0, len(poses)))]
        return dataclasses.replace(
            state,
            x=float(pose[0]),
            y=float(pose[1]),
            theta=float(pose[2]),
        )

    def _build_info(
        self,
        collision: bool,
        state: AgentState | None = None,
        clearance: float | None = None,
    ) -> dict:
        """Construct the info dict for a step or reset.

        Args:
            collision: Whether a boundary collision was detected.
            state:     Current agent state (or ``None`` at reset).
            clearance: Pre-computed clearance in metres; computed if not provided.

        Returns:
            Info dict with ``waypoint``, ``clearance``, ``collision``,
            ``lap_count``, and ``step`` keys.
        """
        active_state = state or self._state
        if clearance is None:
            clearance = self.collision.clearance(active_state) if active_state is not None else 0.0
        wp_info = None
        if self.waypoint_provider is not None and active_state is not None:
            wp_info = self.waypoint_provider.nearest(active_state)
            self._lap_count = self.waypoint_provider.laps_completed

        return {
            "waypoint": wp_info,
            "clearance": clearance,
            "collision": collision,
            "lap_count": self._lap_count,
            "step": self._step,
        }

    def _world_state(self, state: AgentState | None = None) -> WorldState:
        """Build a :class:`WorldState` for the given state (or current internal state).

        Args:
            state: Agent state to use.  Falls back to ``self._state`` if ``None``.
        """
        s = state if state is not None else self._state
        return WorldState(
            world_map=self.world_map,
            agent_states=[s] if s is not None else [],
            waypoints=None,
            step=self._step,
            dt=self.dt,
        )

    def _env_state(self, last_reward: float) -> EnvState:
        """Build an :class:`EnvState` snapshot for the renderer."""
        clearance = self.collision.clearance(self._state) if self._state is not None else 0.0
        obs = self._last_obs or {}
        return EnvState(
            world_map=self.world_map,
            agent_states=[self._state] if self._state is not None else [],
            observations=[obs],
            step=self._step,
            last_reward=last_reward,
            clearance=clearance,
        )
