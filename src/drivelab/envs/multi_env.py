"""Multi-agent PettingZoo Parallel environment: :class:`MultiAgentEnv`.

Implements the PettingZoo Parallel API so all agents act simultaneously.
Compatible with RLlib and Tianshou without modification.

Each agent has its own:

* Plant instance (created by ``plant_factory``).
* Sensor suite (created by ``sensors_factory``).
* Reward function (created by ``reward_factory``).

A single shared map, collision detector, and renderer are used for all agents.
"""

import dataclasses
from collections.abc import Callable
from typing import Any, ClassVar

try:
    from pettingzoo import ParallelEnv  # type: ignore[import-untyped]
except ImportError as _exc:
    raise ImportError(
        "pettingzoo is required for MultiAgentEnv. Install with: pip install pettingzoo"
    ) from _exc

import gymnasium as gym  # type: ignore[import-untyped]

from drivelab.collision.base import BaseCollisionDetector
from drivelab.rendering.base import BaseRenderer, EnvState
from drivelab.rendering.null_renderer import NullRenderer
from drivelab.utils.seeding import spawn_rngs
from drivelab.world.base import BaseMap, WorldState


class MultiAgentEnv(ParallelEnv):
    """PettingZoo Parallel multi-agent environment.

    Args:
        n_agents:        Number of agents.
        plant_factory:   Callable ``() -> BasePlant`` — called once per agent.
        sensors_factory: Callable ``() -> SensorSuite`` — called once per agent.
        world_map:       Shared loaded :class:`~drivelab.world.base.BaseMap`.
        reward_factory:  Callable ``() -> BaseReward`` — called once per agent.
        collision:       Shared :class:`~drivelab.collision.base.BaseCollisionDetector`.
        renderer:        Shared renderer (default ``NullRenderer``).
        half_l:          Half-length of each vehicle bounding box in metres.
        half_w:          Half-width of each vehicle bounding box in metres.
        dt:              Simulation timestep in seconds (default ``0.01``).
        max_steps:       Maximum steps per episode (default ``3000``).
        render_mode:     ``"human"`` or ``None``.

    Raises:
        ValueError: If ``n_agents`` < 1 or bounding-box dimensions are invalid.
    """

    metadata: ClassVar[dict] = {"name": "drivelab_multi", "render_modes": ["human", None]}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(
        self,
        n_agents: int,
        plant_factory: Callable,
        sensors_factory: Callable,
        world_map: BaseMap,
        reward_factory: Callable,
        collision: BaseCollisionDetector,
        renderer: BaseRenderer | None = None,
        half_l: float = 0.29,
        half_w: float = 0.155,
        dt: float = 0.01,
        max_steps: int = 3000,
        render_mode: str | None = None,
    ) -> None:
        """Construct the multi-agent environment."""
        super().__init__()
        if n_agents < 1:
            raise ValueError(f"n_agents must be at least 1, got {n_agents}")
        if half_l <= 0 or half_w <= 0:
            raise ValueError("half_l and half_w must be positive.")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")

        self.possible_agents = [f"agent_{i}" for i in range(n_agents)]
        self.agents = list(self.possible_agents)

        self.plants = {aid: plant_factory() for aid in self.agents}
        self.sensors_suite = {aid: sensors_factory() for aid in self.agents}
        self.rewards_fn = {aid: reward_factory() for aid in self.agents}

        self.world_map = world_map
        self.collision = collision
        self.renderer: BaseRenderer = renderer or NullRenderer()
        self.half_l = half_l
        self.half_w = half_w
        self.dt = dt
        self.max_steps = max_steps
        self.render_mode = render_mode

        # PettingZoo API: dict spaces keyed by agent id
        self.observation_spaces = {
            aid: self.sensors_suite[aid].observation_space for aid in self.agents
        }
        self.action_spaces = {aid: self.plants[aid].action_space for aid in self.agents}

        # Runtime state
        self._states: dict = {}
        self._last_obs: dict = {}
        self._step: int = 0

    # ------------------------------------------------------------------
    # PettingZoo Parallel API
    # ------------------------------------------------------------------

    def observation_space(self, agent: str) -> gym.spaces.Space:
        """Return the observation space for a given agent.

        Args:
            agent: Agent identifier string.

        Returns:
            Gymnasium observation space.
        """
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gym.spaces.Space:
        """Return the action space for a given agent.

        Args:
            agent: Agent identifier string.

        Returns:
            Gymnasium action space.
        """
        return self.action_spaces[agent]

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple:
        """Reset all agents and return initial observations and infos.

        Args:
            seed:    Integer seed for reproducibility.
            options: Unused; reserved for future extension.

        Returns:
            ``({agent_id: obs}, {agent_id: info})``.
        """
        _ = options  # reserved for future use
        self.agents = list(self.possible_agents)
        self.collision.load_map(self.world_map)
        self._step = 0

        rngs = spawn_rngs(seed, len(self.agents) * 2)
        poses = self.world_map.start_poses()

        obs_dict: dict = {}
        info_dict: dict = {}
        for i, aid in enumerate(self.agents):
            plant_rng = rngs[2 * i]
            sensor_rng = rngs[2 * i + 1]
            raw_state = self.plants[aid].reset(plant_rng)
            # Assign distinct start poses if available
            if poses:
                pose = poses[i % len(poses)]
                raw_state = dataclasses.replace(
                    raw_state,
                    x=float(pose[0]),
                    y=float(pose[1]),
                    theta=float(pose[2]),
                )
            self._states[aid] = raw_state
            self.sensors_suite[aid].reset(self.world_map, sensor_rng)
            world = self._world_state()
            obs = self.sensors_suite[aid].observe(raw_state, world)
            info = {"clearance": self.collision.clearance(raw_state), "collision": False}
            self.rewards_fn[aid].on_reset(obs, info)
            obs_dict[aid] = obs
            info_dict[aid] = info
            self._last_obs[aid] = obs

        return obs_dict, info_dict

    def step(self, actions: dict) -> tuple:
        """Apply actions for all agents and return transitions.

        Args:
            actions: ``{agent_id: action_array}`` for all active agents.

        Returns:
            ``(obs, rewards, terminations, truncations, infos)``
            each a dict keyed by agent id.
        """
        # Step all plants
        next_states = {}
        for aid in self.agents:
            next_states[aid] = self.plants[aid].step(self._states[aid], actions[aid], self.dt)

        # Agent-vs-agent collision matrix
        state_list = [next_states[aid] for aid in self.agents]
        coll_matrix = self.collision.agent_vs_agent_matrix(state_list)

        world = self._world_state_for(next_states)
        obs_out: dict = {}
        rewards_out: dict = {}
        terminations_out: dict = {}
        truncations_out: dict = {}
        infos_out: dict = {}

        for i, aid in enumerate(self.agents):
            b_coll = self.collision.agent_vs_boundary(next_states[aid])
            a_coll = bool(coll_matrix[i].any())
            done = b_coll or a_coll
            obs = self.sensors_suite[aid].observe(next_states[aid], world)
            info = {
                "clearance": self.collision.clearance(next_states[aid]),
                "collision": done,
            }
            rew = self.rewards_fn[aid].compute(self._last_obs.get(aid, {}), actions[aid], obs, info)
            obs_out[aid] = obs
            rewards_out[aid] = float(rew)
            terminations_out[aid] = done
            truncations_out[aid] = self._step >= self.max_steps - 1
            infos_out[aid] = info
            self._last_obs[aid] = obs

        self._states = next_states
        self._step += 1

        # Remove terminated/truncated agents
        self.agents = [
            aid for aid in self.agents if not terminations_out[aid] and not truncations_out[aid]
        ]

        if self.render_mode == "human":
            self.renderer.render(self._env_state())

        return obs_out, rewards_out, terminations_out, truncations_out, infos_out

    def close(self) -> None:
        """Release renderer resources."""
        self.renderer.close()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _world_state(self) -> WorldState:
        """Build a :class:`WorldState` from the current agent states."""
        return WorldState(
            world_map=self.world_map,
            agent_states=list(self._states.values()),
            waypoints=None,
            step=self._step,
            dt=self.dt,
        )

    def _world_state_for(self, states: dict) -> WorldState:
        """Build a :class:`WorldState` from a given states dict."""
        return WorldState(
            world_map=self.world_map,
            agent_states=list(states.values()),
            waypoints=None,
            step=self._step,
            dt=self.dt,
        )

    def _env_state(self) -> EnvState:
        """Build an :class:`EnvState` snapshot for the renderer."""
        first_aid = self.possible_agents[0]
        first_state = self._states.get(first_aid)
        clearance = self.collision.clearance(first_state) if first_state is not None else 0.0
        return EnvState(
            world_map=self.world_map,
            agent_states=list(self._states.values()),
            observations=list(self._last_obs.values()),
            step=self._step,
            last_reward=0.0,
            clearance=clearance,
        )
