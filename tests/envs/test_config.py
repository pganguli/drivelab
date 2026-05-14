"""Integration tests for build_env_from_config — YAML → ModularEnv wiring."""

import imageio.v3 as iio
import numpy as np
import pytest
import yaml

from drivelab.utils.config import build_env_from_config


@pytest.fixture(name="config_with_waypoints")
def fixture_config_with_waypoints(tmp_path):
    """Write a minimal YAML config + map + waypoints TSV to tmp_path.

    Returns the path to the config YAML.
    """
    # --- map (50x50, walls at border) ---
    size = 50
    img = np.ones((size, size), dtype=np.uint8) * 255
    img[:2, :] = 0
    img[-2:, :] = 0
    img[:, :2] = 0
    img[:, -2:] = 0
    iio.imwrite(str(tmp_path / "map.png"), img)

    map_yaml = {
        "image": "map.png",
        "resolution": 0.05,
        "origin": [0.0, 0.0, 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
        "start_poses": [[1.2, 1.2, 0.0]],
        "track_width": 1.5,
    }
    with open(tmp_path / "map.yaml", "w", encoding="utf-8") as fh:
        yaml.dump(map_yaml, fh)

    # --- circular waypoints TSV ---
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    xs = 1.2 + 0.5 * np.cos(angles)
    ys = 1.2 + 0.5 * np.sin(angles)
    lines = ["x\ty"]
    for x, y in zip(xs, ys, strict=True):
        lines.append(f"{x}\t{y}")
    (tmp_path / "waypoints.tsv").write_text("\n".join(lines), encoding="utf-8")

    # --- env config YAML ---
    cfg = {
        "platform": "vehicle2",
        "map": "map.yaml",
        "plant": {
            "type": "single_track_drift",
            "vehicle_id": 2,
        },
        "sensors": [
            {"type": "lidar", "num_beams": 10, "fov": 3.14, "max_range": 5.0, "noise": []},
        ],
        "waypoints": "waypoints.tsv",
        "waypoint_columns": ["x", "y"],
        "reward": {
            "type": "composite",
            "components": [
                {"type": "progress", "scale": 1.0},
                {"type": "cross_track_error", "scale": 0.5},
                {"type": "collision_penalty", "scale": 5.0},
            ],
        },
        "collision": {"type": "edt_sat", "car_length": 0.58, "car_width": 0.31},
        "dt": 0.01,
        "max_steps": 10,
    }
    config_path = str(tmp_path / "env.yaml")
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh)

    return config_path


class TestBuildEnvFromConfigWaypoints:
    """Verify that build_env_from_config wires WaypointProvider into the env."""

    def test_waypoint_info_populated_after_reset(self, config_with_waypoints):
        """info['waypoint'] must be a WaypointInfo (not None) after reset()."""
        from drivelab.types import WaypointInfo

        env = build_env_from_config(config_with_waypoints)
        _, info = env.reset(seed=0)
        env.close()

        assert info["waypoint"] is not None
        assert isinstance(info["waypoint"], WaypointInfo)

    def test_waypoint_info_populated_after_step(self, config_with_waypoints):
        """info['waypoint'] must be a WaypointInfo (not None) after step()."""
        from drivelab.types import WaypointInfo

        env = build_env_from_config(config_with_waypoints)
        env.reset(seed=0)
        _, _, _, _, info = env.step(env.action_space.sample())
        env.close()

        assert info["waypoint"] is not None
        assert isinstance(info["waypoint"], WaypointInfo)

    def test_progress_reward_nonzero_after_movement(self, config_with_waypoints):
        """ProgressReward must yield a non-trivially-zero total after forward motion."""
        env = build_env_from_config(config_with_waypoints)
        env.reset(seed=0)

        rewards = []
        for _ in range(5):
            _, rew, terminated, truncated, _ = env.step(
                np.array([0.0, 2.0])  # throttle only
            )
            rewards.append(rew)
            if terminated or truncated:
                break
        env.close()

        # At least one non-zero reward means the waypoint wiring is live
        assert any(r != 0.0 for r in rewards)

    def test_no_waypoints_key_gives_none(self, tmp_path):
        """When the YAML has no 'waypoints' key, info['waypoint'] must be None."""
        size = 50
        img = np.ones((size, size), dtype=np.uint8) * 255
        img[:2, :] = 0
        img[-2:, :] = 0
        img[:, :2] = 0
        img[:, -2:] = 0
        iio.imwrite(str(tmp_path / "map.png"), img)

        map_yaml = {
            "image": "map.png",
            "resolution": 0.05,
            "origin": [0.0, 0.0, 0.0],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.196,
            "start_poses": [[1.2, 1.2, 0.0]],
        }
        with open(tmp_path / "map.yaml", "w", encoding="utf-8") as fh:
            yaml.dump(map_yaml, fh)

        cfg = {
            "platform": "vehicle2",
            "map": "map.yaml",
            "plant": {"type": "single_track_drift", "vehicle_id": 2},
            "sensors": [
                {"type": "lidar", "num_beams": 5, "fov": 3.14, "max_range": 5.0, "noise": []}
            ],
            "reward": {"type": "progress"},
            "dt": 0.01,
            "max_steps": 5,
        }
        config_path = str(tmp_path / "no_wp.yaml")
        with open(config_path, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh)

        env = build_env_from_config(config_path)
        _, info = env.reset(seed=0)
        env.close()

        assert info["waypoint"] is None

    def test_lap_count_increments_on_wraparound(self, config_with_waypoints):
        """info['lap_count'] must increment when WaypointProvider detects a lap."""
        env = build_env_from_config(config_with_waypoints)
        env.reset(seed=0)

        # Confirm lap_count starts at 0
        assert env._lap_count == 0

        # Force a start/finish crossing: put _last_idx near the end of the
        # waypoint sequence and teleport the car to waypoint 0 so that the
        # very next nearest() call sees a wrap-around.
        wp = env.waypoint_provider
        n = len(wp.waypoints.col("x"))
        wp._last_idx = n - 1  # — near end of track

        # Teleport env._state to waypoint 0's position (the start/finish line).
        from drivelab.types import AgentState
        wp0_x = float(wp.waypoints.col("x")[0])
        wp0_y = float(wp.waypoints.col("y")[0])
        env._state = AgentState(
            x=wp0_x, y=wp0_y, theta=0.0,
            vx=0.0, vy=0.0, yaw_rate=0.0, steer_angle=0.0,
        )

        _, _, _, _, info = env.step(np.zeros(2))
        env.close()

        assert info["lap_count"] == 1
