"""Tests for drivelab.registry — register_platform, list_platforms, make_env."""

import pytest

from drivelab import registry


class TestRegisterPlatform:
    """Tests for the @register_platform decorator."""

    def test_duplicate_registration_raises(self):
        """Registering a name that already exists must raise ValueError."""
        with pytest.raises(ValueError, match="already registered"):
            @registry.register_platform("f1tenth")
            class _Duplicate:
                pass

    def test_new_platform_registration_and_cleanup(self):
        """A new platform name can be registered; clean up after the test."""
        @registry.register_platform("_test_dummy_platform")
        class _Dummy:
            pass

        assert "_test_dummy_platform" in registry._REGISTRY
        del registry._REGISTRY["_test_dummy_platform"]


class TestListPlatforms:
    """Tests for list_platforms()."""

    def test_returns_sorted_list(self):
        """list_platforms() must return a sorted list containing 'f1tenth'."""
        platforms = registry.list_platforms()
        assert isinstance(platforms, list)
        assert "f1tenth" in platforms
        assert platforms == sorted(platforms)


class TestMakeEnv:
    """Tests for make_env() dispatch logic."""

    def test_unknown_platform_raises(self):
        """Unregistered platform name must raise ValueError."""
        with pytest.raises(ValueError, match="Unknown platform"):
            registry.make_env("nonexistent_xyz_platform", map_path="dummy.yaml")

    def test_missing_map_path_raises(self):
        """Platform-based creation without map_path must raise ValueError."""
        with pytest.raises(ValueError, match="map_path is required"):
            registry.make_env("f1tenth")

    def test_make_env_f1tenth_from_map(self, simple_map_path):
        """make_env('f1tenth', map_path=...) must return a working ModularEnv."""
        from drivelab.envs.base_env import ModularEnv

        env = registry.make_env("f1tenth", map_path=simple_map_path)
        assert isinstance(env, ModularEnv)
        obs, info = env.reset(seed=0)
        assert "lidar" in obs
        env.close()

    def test_make_env_with_config_kwarg(self, tmp_path):
        """make_env(..., config=path) must delegate to build_env_from_config."""
        import imageio.v3 as iio
        import numpy as np
        import yaml

        # Build a minimal config on disk
        size = 50
        img = np.ones((size, size), dtype=np.uint8) * 255
        img[:2, :] = 0; img[-2:, :] = 0; img[:, :2] = 0; img[:, -2:] = 0
        iio.imwrite(str(tmp_path / "m.png"), img)
        with open(tmp_path / "m.yaml", "w") as f:
            yaml.dump({"image": "m.png", "resolution": 0.05, "origin": [0, 0, 0],
                       "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196,
                       "start_poses": [[1.2, 1.2, 0.0]]}, f)
        cfg = {
            "map": "m.yaml",
            "plant": {"type": "dynamic_bicycle_pacejka", "params": "f1tenth"},
            "sensors": [{"type": "lidar", "num_beams": 5, "fov": 3.14, "max_range": 5.0, "noise": []}],
            "reward": {"type": "progress"},
            "dt": 0.01, "max_steps": 5,
        }
        config_path = str(tmp_path / "env.yaml")
        with open(config_path, "w") as f:
            yaml.dump(cfg, f)

        env = registry.make_env("anything", config=config_path)
        assert env is not None
        env.close()

    def test_make_env_with_yaml_path_as_first_arg(self, tmp_path):
        """make_env('<path>.yaml') must treat the first arg as a config path."""
        import imageio.v3 as iio
        import numpy as np
        import yaml

        size = 50
        img = np.ones((size, size), dtype=np.uint8) * 255
        img[:2, :] = 0; img[-2:, :] = 0; img[:, :2] = 0; img[:, -2:] = 0
        iio.imwrite(str(tmp_path / "m.png"), img)
        with open(tmp_path / "m.yaml", "w") as f:
            yaml.dump({"image": "m.png", "resolution": 0.05, "origin": [0, 0, 0],
                       "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196,
                       "start_poses": [[1.2, 1.2, 0.0]]}, f)
        cfg = {
            "map": "m.yaml",
            "plant": {"type": "dynamic_bicycle_pacejka", "params": "f1tenth"},
            "sensors": [{"type": "lidar", "num_beams": 5, "fov": 3.14, "max_range": 5.0, "noise": []}],
            "reward": {"type": "progress"},
            "dt": 0.01, "max_steps": 5,
        }
        config_path = str(tmp_path / "env.yaml")
        with open(config_path, "w") as f:
            yaml.dump(cfg, f)

        env = registry.make_env(config_path)
        assert env is not None
        env.close()

    def test_platform_without_make_env_method_raises(self, simple_map_path):
        """A registered platform that lacks make_env() must raise ValueError."""
        @registry.register_platform("_test_no_make_env")
        class _NoMethod:
            pass

        try:
            with pytest.raises(ValueError, match="make_env"):
                registry.make_env("_test_no_make_env", map_path=simple_map_path)
        finally:
            del registry._REGISTRY["_test_no_make_env"]
