"""Tests for drivelab.envs.multi_env — MultiAgentEnv (PettingZoo Parallel API)."""

import numpy as np
import pytest

from drivelab.envs.multi_env import MultiAgentEnv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(name="multi_env")
def fixture_multi_env(loaded_map, f1tenth_params):
    """Return a 2-agent MultiAgentEnv backed by the minimal test map."""
    from drivelab.collision.edt_sat import EDTSATCollisionDetector
    from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
    from drivelab.rendering.null_renderer import NullRenderer
    from drivelab.reward.progress import ProgressReward
    from drivelab.sensors.base import SensorSuite
    from drivelab.sensors.lidar import LidarSensor

    return MultiAgentEnv(
        n_agents=2,
        plant_factory=lambda: DynamicBicyclePacejka(params=f1tenth_params),
        sensors_factory=lambda: SensorSuite([LidarSensor(num_beams=5, max_range=5.0)]),
        world_map=loaded_map,
        reward_factory=lambda: ProgressReward(scale=1.0),
        collision=EDTSATCollisionDetector(half_l=0.29, half_w=0.155),
        renderer=NullRenderer(),
        dt=0.01,
        max_steps=10,
    )


@pytest.fixture(name="multi_env_human")
def fixture_multi_env_human(loaded_map, f1tenth_params):
    """Return a 1-agent MultiAgentEnv with render_mode='human' and NullRenderer."""
    from drivelab.collision.edt_sat import EDTSATCollisionDetector
    from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
    from drivelab.rendering.null_renderer import NullRenderer
    from drivelab.reward.progress import ProgressReward
    from drivelab.sensors.base import SensorSuite
    from drivelab.sensors.lidar import LidarSensor

    return MultiAgentEnv(
        n_agents=1,
        plant_factory=lambda: DynamicBicyclePacejka(params=f1tenth_params),
        sensors_factory=lambda: SensorSuite([LidarSensor(num_beams=5, max_range=5.0)]),
        world_map=loaded_map,
        reward_factory=lambda: ProgressReward(scale=1.0),
        collision=EDTSATCollisionDetector(half_l=0.29, half_w=0.155),
        renderer=NullRenderer(),
        dt=0.01,
        max_steps=10,
        render_mode="human",
    )


# ---------------------------------------------------------------------------
# Init validation
# ---------------------------------------------------------------------------

class TestMultiAgentEnvInit:
    """Tests for MultiAgentEnv.__init__ argument validation."""

    def test_zero_agents_raises(self, loaded_map, f1tenth_params):
        """n_agents < 1 must raise ValueError."""
        from drivelab.collision.edt_sat import EDTSATCollisionDetector
        from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
        from drivelab.reward.progress import ProgressReward
        from drivelab.sensors.base import SensorSuite
        from drivelab.sensors.lidar import LidarSensor

        with pytest.raises(ValueError, match="n_agents"):
            MultiAgentEnv(
                n_agents=0,
                plant_factory=lambda: DynamicBicyclePacejka(params=f1tenth_params),
                sensors_factory=lambda: SensorSuite([LidarSensor(num_beams=5)]),
                world_map=loaded_map,
                reward_factory=lambda: ProgressReward(),
                collision=EDTSATCollisionDetector(half_l=0.1, half_w=0.05),
            )

    def test_nonpositive_half_l_raises(self, loaded_map, f1tenth_params):
        """half_l <= 0 must raise ValueError."""
        from drivelab.collision.edt_sat import EDTSATCollisionDetector
        from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
        from drivelab.reward.progress import ProgressReward
        from drivelab.sensors.base import SensorSuite
        from drivelab.sensors.lidar import LidarSensor

        with pytest.raises(ValueError, match="positive"):
            MultiAgentEnv(
                n_agents=1,
                plant_factory=lambda: DynamicBicyclePacejka(params=f1tenth_params),
                sensors_factory=lambda: SensorSuite([LidarSensor(num_beams=5)]),
                world_map=loaded_map,
                reward_factory=lambda: ProgressReward(),
                collision=EDTSATCollisionDetector(half_l=0.1, half_w=0.05),
                half_l=0.0,
            )

    def test_nonpositive_dt_raises(self, loaded_map, f1tenth_params):
        """dt <= 0 must raise ValueError."""
        from drivelab.collision.edt_sat import EDTSATCollisionDetector
        from drivelab.plant.dynamic_bicycle_pacejka import DynamicBicyclePacejka
        from drivelab.reward.progress import ProgressReward
        from drivelab.sensors.base import SensorSuite
        from drivelab.sensors.lidar import LidarSensor

        with pytest.raises(ValueError, match="dt"):
            MultiAgentEnv(
                n_agents=1,
                plant_factory=lambda: DynamicBicyclePacejka(params=f1tenth_params),
                sensors_factory=lambda: SensorSuite([LidarSensor(num_beams=5)]),
                world_map=loaded_map,
                reward_factory=lambda: ProgressReward(),
                collision=EDTSATCollisionDetector(half_l=0.1, half_w=0.05),
                dt=0.0,
            )


# ---------------------------------------------------------------------------
# PettingZoo Parallel API
# ---------------------------------------------------------------------------

class TestMultiAgentEnvAPI:
    """Tests for the PettingZoo Parallel API helper methods."""

    def test_possible_agents_count(self, multi_env):
        """possible_agents must have the requested number of agents."""
        assert len(multi_env.possible_agents) == 2

    def test_agent_ids_naming(self, multi_env):
        """Agent IDs must follow the 'agent_N' convention."""
        assert multi_env.possible_agents == ["agent_0", "agent_1"]

    def test_observation_space_per_agent(self, multi_env):
        """observation_space(agent) must include a 'lidar' subspace."""
        for aid in multi_env.possible_agents:
            space = multi_env.observation_space(aid)
            assert "lidar" in space.spaces

    def test_action_space_per_agent(self, multi_env):
        """action_space(agent) must be a 2-D Box."""
        for aid in multi_env.possible_agents:
            space = multi_env.action_space(aid)
            assert space.shape == (2,)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

class TestMultiAgentEnvReset:
    """Tests for MultiAgentEnv.reset()."""

    def test_reset_returns_obs_and_info(self, multi_env):
        """reset() must return (obs_dict, info_dict)."""
        obs, info = multi_env.reset(seed=0)
        assert isinstance(obs, dict)
        assert isinstance(info, dict)

    def test_obs_has_key_per_agent(self, multi_env):
        """Observation dict must have an entry for every agent."""
        obs, _ = multi_env.reset(seed=0)
        for aid in multi_env.possible_agents:
            assert aid in obs

    def test_info_has_clearance_and_collision(self, multi_env):
        """Info dict must contain 'clearance' and 'collision' per agent."""
        _, info = multi_env.reset(seed=0)
        for aid in multi_env.possible_agents:
            assert "clearance" in info[aid]
            assert "collision" in info[aid]

    def test_collision_false_at_start(self, multi_env):
        """Collision flag must be False for all agents after reset."""
        _, info = multi_env.reset(seed=0)
        for aid in multi_env.possible_agents:
            assert info[aid]["collision"] is False

    def test_step_counter_reset_to_zero(self, multi_env):
        """Internal step counter must be 0 after reset."""
        multi_env.reset(seed=0)
        assert multi_env._step == 0

    def test_agents_list_restored(self, multi_env):
        """agents list must equal possible_agents after reset."""
        multi_env.reset(seed=0)
        assert multi_env.agents == multi_env.possible_agents

    def test_deterministic_with_same_seed(self, multi_env):
        """Same seed must produce the same initial observations."""
        obs1, _ = multi_env.reset(seed=42)
        obs2, _ = multi_env.reset(seed=42)
        for aid in multi_env.possible_agents:
            np.testing.assert_array_equal(obs1[aid]["lidar"], obs2[aid]["lidar"])


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------

class TestMultiAgentEnvStep:
    """Tests for MultiAgentEnv.step()."""

    def test_step_returns_five_elements(self, multi_env):
        """step() must return a 5-tuple of dicts."""
        multi_env.reset(seed=0)
        actions = {aid: np.array([0.0, 0.5]) for aid in multi_env.agents}
        result = multi_env.step(actions)
        assert len(result) == 5

    def test_obs_keys_match_agents(self, multi_env):
        """Obs dict from step must have a key for every (active) agent."""
        multi_env.reset(seed=0)
        actions = {aid: np.array([0.0, 0.5]) for aid in multi_env.agents}
        obs, _, _, _, _ = multi_env.step(actions)
        for aid in multi_env.possible_agents:
            assert aid in obs

    def test_reward_is_float_per_agent(self, multi_env):
        """Each agent reward must be a Python float."""
        multi_env.reset(seed=0)
        actions = {aid: np.array([0.0, 0.5]) for aid in multi_env.agents}
        _, rews, _, _, _ = multi_env.step(actions)
        for aid in multi_env.possible_agents:
            assert isinstance(rews[aid], float)

    def test_episode_ends_within_max_steps(self, multi_env):
        """Episode must end (terminate or truncate) by max_steps steps."""
        multi_env.reset(seed=0)
        ended = {aid: False for aid in multi_env.possible_agents}
        for _ in range(multi_env.max_steps + 1):
            if not multi_env.agents:
                break
            actions = {aid: np.array([0.0, 0.0]) for aid in multi_env.agents}
            _, _, terms, truncs, _ = multi_env.step(actions)
            for aid in multi_env.possible_agents:
                if terms.get(aid, False) or truncs.get(aid, False):
                    ended[aid] = True
            if all(ended.values()):
                break
        assert all(ended.values())

    def test_render_human_mode_does_not_raise(self, multi_env_human):
        """step() with render_mode='human' must not raise."""
        multi_env_human.reset(seed=0)
        actions = {aid: np.array([0.0, 0.5]) for aid in multi_env_human.agents}
        multi_env_human.step(actions)  # triggers _env_state() + NullRenderer.render()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class TestMultiAgentEnvLifecycle:
    """Tests for close and private helper methods."""

    def test_close_does_not_raise(self, multi_env):
        """close() must not raise."""
        multi_env.reset(seed=0)
        multi_env.close()

    def test_world_state_after_reset(self, multi_env):
        """_world_state() must return a WorldState with all agent states."""
        from drivelab.world.base import WorldState
        multi_env.reset(seed=0)
        ws = multi_env._world_state()
        assert isinstance(ws, WorldState)
        assert len(ws.agent_states) == len(multi_env.possible_agents)

    def test_world_state_for(self, multi_env):
        """_world_state_for(states) must return a WorldState from the given dict."""
        from drivelab.world.base import WorldState
        multi_env.reset(seed=0)
        ws = multi_env._world_state_for(multi_env._states)
        assert isinstance(ws, WorldState)
