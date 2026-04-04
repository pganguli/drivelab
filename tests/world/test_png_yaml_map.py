"""Tests for drivelab.world.png_yaml_map — PNGYAMLMap."""

import numpy as np
import pytest

from drivelab.world.png_yaml_map import PNGYAMLMap


class TestPNGYAMLMap:
    """Tests for the ROS-format occupancy grid map loader."""

    def test_load_creates_occupancy(self, loaded_map):
        """load() must produce a 2-D boolean occupancy array."""
        assert loaded_map.occupancy.ndim == 2
        assert loaded_map.occupancy.dtype == bool

    def test_load_creates_edt(self, loaded_map):
        """load() must produce a non-negative float EDT array."""
        assert loaded_map.edt.shape == loaded_map.occupancy.shape
        assert np.all(loaded_map.edt >= 0)

    def test_walls_have_zero_edt(self, loaded_map):
        """Occupied cells must have EDT value of 0."""
        occupied = loaded_map.occupancy
        assert np.all(loaded_map.edt[occupied] == pytest.approx(0.0))

    def test_free_interior_has_positive_edt(self, loaded_map):
        """Free cells must have positive EDT (distance > 0)."""
        free = ~loaded_map.occupancy
        assert np.all(loaded_map.edt[free] > 0)

    def test_start_poses_returned(self, loaded_map):
        """start_poses() must return the poses from the YAML."""
        poses = loaded_map.start_poses()
        assert len(poses) == 1
        np.testing.assert_array_almost_equal(poses[0], [1.2, 1.2, 0.0])

    def test_world_to_map_origin(self, loaded_map):
        """world_to_map(origin) must map to the bottom-left-ish corner."""
        row, col = loaded_map.world_to_map(0.0, 0.0)
        assert 0 <= row < loaded_map.occupancy.shape[0]
        assert 0 <= col < loaded_map.occupancy.shape[1]

    def test_world_to_map_map_to_world_roundtrip(self, loaded_map):
        """world_to_map → map_to_world must approximately round-trip."""
        x_in, y_in = 1.0, 1.0
        row, col = loaded_map.world_to_map(x_in, y_in)
        x_out, y_out = loaded_map.map_to_world(row, col)
        res = loaded_map.resolution
        assert abs(x_out - x_in) <= res
        assert abs(y_out - y_in) <= res

    def test_resolution_stored(self, loaded_map):
        """Resolution must be stored from YAML."""
        assert loaded_map.resolution == pytest.approx(0.05)

    def test_out_of_bounds_coords_clamped(self, loaded_map):
        """world_to_map() must clamp out-of-bounds coordinates."""
        h, w = loaded_map.occupancy.shape
        row, col = loaded_map.world_to_map(-9999.0, -9999.0)
        assert 0 <= row < h
        assert 0 <= col < w

    def test_unloaded_map_raises_on_use(self):
        """Methods on an unloaded map must raise RuntimeError."""
        m = PNGYAMLMap()
        with pytest.raises(RuntimeError, match=r"load\(\)"):
            m.world_to_map(0.0, 0.0)

    def test_missing_yaml_raises(self, tmp_path):
        """load() with a nonexistent YAML must raise FileNotFoundError."""
        m = PNGYAMLMap()
        with pytest.raises(FileNotFoundError):
            m.load(str(tmp_path / "nonexistent.yaml"))

    def test_missing_keys_in_yaml_raises(self, tmp_path):
        """load() with incomplete YAML must raise ValueError."""
        import yaml
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(yaml.dump({"image": "x.png"}), encoding="utf-8")
        m = PNGYAMLMap()
        with pytest.raises(ValueError, match="missing required keys"):
            m.load(str(bad_yaml))

    def test_as_rgb_shape(self, loaded_map):
        """as_rgb() must return an (H, W, 3) uint8 array."""
        rgb = loaded_map.as_rgb()
        assert rgb.ndim == 3
        assert rgb.shape[2] == 3
        assert rgb.dtype == np.uint8

    def test_clearance_at_open_space(self, loaded_map):
        """clearance_at() inside free space must be positive."""
        c = loaded_map.clearance_at(1.2, 1.2)
        assert c > 0.0


# ---------------------------------------------------------------------------
# BaseMap default implementations (clearance_at_batch, clearance_at OOB)
# ---------------------------------------------------------------------------

class TestBaseMapDefaults:
    """Test BaseMap methods that are NOT overridden by PNGYAMLMap."""

    def _make_stub_map_oob(self):
        """Return a minimal concrete BaseMap whose world_to_map always returns (-1, -1)."""
        from drivelab.world.base import BaseMap

        class _OOBMap(BaseMap):
            def load(self, source): pass
            def world_to_map(self, x, y): return (-1, -1)  # always out of bounds
            def map_to_world(self, row, col): return (0.0, 0.0)
            def start_poses(self): return []
            def as_rgb(self): return np.zeros((3, 3, 3), dtype=np.uint8)

        m = _OOBMap()
        m.edt = np.ones((3, 3), dtype=np.float64)
        return m

    def _make_stub_map_valid(self):
        """Return a minimal concrete BaseMap whose world_to_map always returns (1, 1)."""
        from drivelab.world.base import BaseMap

        class _ValidMap(BaseMap):
            def load(self, source): pass
            def world_to_map(self, x, y): return (1, 1)
            def map_to_world(self, row, col): return (0.0, 0.0)
            def start_poses(self): return []
            def as_rgb(self): return np.zeros((3, 3, 3), dtype=np.uint8)

        m = _ValidMap()
        m.edt = np.full((3, 3), 2.0, dtype=np.float64)
        return m

    def test_clearance_at_out_of_bounds_returns_zero(self):
        """clearance_at with out-of-bounds pixel indices must return 0.0."""
        m = self._make_stub_map_oob()
        assert m.clearance_at(0.0, 0.0) == 0.0

    def test_clearance_at_batch_default_loops_clearance_at(self):
        """Default clearance_at_batch must call clearance_at for each point."""
        m = self._make_stub_map_valid()
        pts = np.array([[0.0, 0.0], [1.0, 0.0]])
        result = m.clearance_at_batch(pts)
        assert result.shape == (2,)
        np.testing.assert_array_equal(result, [2.0, 2.0])


# ---------------------------------------------------------------------------
# WorldState.agent()
# ---------------------------------------------------------------------------

class TestWorldStateAgent:
    """Tests for WorldState.agent() method."""

    def test_agent_valid_index(self, loaded_map):
        """WorldState.agent(0) must return the first AgentState."""
        from drivelab.types import AgentState
        from drivelab.world.base import WorldState

        state = AgentState(x=1.0, y=1.0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        ws = WorldState(world_map=loaded_map, agent_states=[state], waypoints=None,
                        step=0, dt=0.01)
        assert ws.agent(0) is state

    def test_agent_out_of_range_raises(self, loaded_map):
        """WorldState.agent() with an out-of-range index must raise IndexError."""
        from drivelab.types import AgentState
        from drivelab.world.base import WorldState

        state = AgentState(x=1.0, y=1.0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        ws = WorldState(world_map=loaded_map, agent_states=[state], waypoints=None,
                        step=0, dt=0.01)
        with pytest.raises(IndexError):
            ws.agent(5)
