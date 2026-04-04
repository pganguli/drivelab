"""Tests for drivelab.sensors.lidar — LidarSensor and sphere-tracing ray-caster."""

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

from drivelab.sensors.lidar import LidarSensor, _raycast_sphere
from drivelab.types import AgentState
from drivelab.world.base import WorldState


def _make_edt(grid: np.ndarray) -> np.ndarray:
    """Compute pixel-space EDT (float32) for a boolean occupancy grid."""
    return distance_transform_edt(~grid).astype(np.float32)


class TestRaycastSphere:
    """Tests for the _raycast_sphere internal helper."""

    @pytest.fixture(name="open_grid")
    def fixture_open_grid(self):
        """20x20 all-free grid (no obstacles)."""
        grid = np.zeros((20, 20), dtype=bool)
        return grid, _make_edt(grid)

    @pytest.fixture(name="walled_grid")
    def fixture_walled_grid(self):
        """20x20 grid with a wall at column 10."""
        grid = np.zeros((20, 20), dtype=bool)
        grid[:, 10] = True
        return grid, _make_edt(grid)

    def test_returns_max_range_in_open_space(self, open_grid):
        """Ray into open space must return max_range_px."""
        grid, edt = open_grid
        dist = _raycast_sphere(grid, edt, 5.0, 5.0, 0.0, 100.0)
        assert dist == pytest.approx(100.0)

    def test_hits_wall(self, walled_grid):
        """Ray aimed at a wall must return a distance less than max_range."""
        grid, edt = walled_grid
        dist = _raycast_sphere(grid, edt, 5.0, 5.0, 0.0, 100.0)  # east = towards col 10
        assert dist < 100.0
        assert dist == pytest.approx(5.0, abs=1.5)

    def test_out_of_bounds_returns_max_range(self, open_grid):
        """Ray leaving the grid must return max_range_px."""
        grid, edt = open_grid
        dist = _raycast_sphere(grid, edt, 5.0, 5.0, np.pi, 100.0)  # west
        assert dist == pytest.approx(100.0)


class TestLidarSensor:
    """Tests for LidarSensor."""

    @pytest.fixture(name="lidar")
    def fixture_lidar(self):
        """Small lidar for fast tests."""
        return LidarSensor(num_beams=9, fov=3.14, max_range=5.0)

    def test_observation_space_shape(self, lidar):
        """observation_space shape must equal (num_beams,)."""
        assert lidar.observation_space.shape == (9,)

    def test_ranges_in_valid_range(self, lidar, loaded_map, moving_state):
        """observe_perfect() must return ranges in [0, max_range]."""
        world = WorldState(world_map=loaded_map, agent_states=[moving_state],
                           waypoints=None, step=0, dt=0.01)
        obs = lidar.observe_perfect(moving_state, world)
        ranges = obs["ranges"]
        assert np.all(ranges >= 0)
        assert np.all(ranges <= lidar.max_range)

    def test_ranges_shorter_near_wall(self, lidar, loaded_map):
        """Agent near a wall must see shorter ranges than one far from walls."""
        # Agent very close to the right wall (x close to map boundary)
        state_near = AgentState(x=2.3, y=1.2, theta=0.0, vx=0, vy=0,
                                yaw_rate=0, steer_angle=0)
        state_far = AgentState(x=1.2, y=1.2, theta=0.0, vx=0, vy=0,
                               yaw_rate=0, steer_angle=0)
        world_near = WorldState(world_map=loaded_map, agent_states=[state_near],
                                waypoints=None, step=0, dt=0.01)
        world_far = WorldState(world_map=loaded_map, agent_states=[state_far],
                               waypoints=None, step=0, dt=0.01)
        obs_near = lidar.observe_perfect(state_near, world_near)
        obs_far = lidar.observe_perfect(state_far, world_far)
        assert obs_near["ranges"].min() < obs_far["ranges"].min()

    def test_invalid_num_beams_raises(self):
        """num_beams < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="num_beams must be at least 1"):
            LidarSensor(num_beams=0)

    def test_invalid_fov_raises(self):
        """Non-positive fov must raise ValueError."""
        with pytest.raises(ValueError, match="fov must be positive"):
            LidarSensor(fov=-1.0)

    def test_invalid_max_range_raises(self):
        """Non-positive max_range must raise ValueError."""
        with pytest.raises(ValueError, match="max_range must be positive"):
            LidarSensor(max_range=0.0)

    def test_noise_pipeline_applied(self, loaded_map, moving_state):
        """A GaussianNoise filter must produce different results than perfect."""
        from drivelab.sensors.noise.gaussian import GaussianNoise
        noisy_lidar = LidarSensor(
            num_beams=9, fov=3.14, max_range=5.0,
            noise_pipeline=[GaussianNoise("ranges", std=0.5)],
        )
        rng = np.random.default_rng(1)
        noisy_lidar.reset(loaded_map, rng)
        world = WorldState(world_map=loaded_map, agent_states=[moving_state],
                           waypoints=None, step=0, dt=0.01)
        perfect = noisy_lidar.observe_perfect(moving_state, world)
        noisy = noisy_lidar.observe(moving_state, world)
        assert not np.allclose(perfect["ranges"], noisy["ranges"])
