"""Tests for drivelab.utils — seeding, config, and waypoint utilities."""


import numpy as np
import pytest
import yaml

from drivelab.types import Waypoints
from drivelab.utils.config import (
    build_plant,
    load_yaml,
)
from drivelab.utils.seeding import child_rng, spawn_rngs
from drivelab.utils.waypoint_utils import WaypointProvider, load_waypoints


class TestSeeding:
    """Tests for drivelab.utils.seeding."""

    def test_spawn_rngs_count(self):
        """spawn_rngs must return exactly n generators."""
        rngs = spawn_rngs(42, 5)
        assert len(rngs) == 5

    def test_spawn_rngs_are_independent(self):
        """Generators from the same seed must produce different values."""
        a, b = spawn_rngs(42, 2)
        assert a.integers(0, 1000) != b.integers(0, 1000)

    def test_spawn_rngs_deterministic(self):
        """Same seed must produce the same sequence."""
        rngs1 = spawn_rngs(7, 3)
        rngs2 = spawn_rngs(7, 3)
        for r1, r2 in zip(rngs1, rngs2, strict=True):
            assert r1.integers(0, 10000) == r2.integers(0, 10000)

    def test_spawn_rngs_none_seed(self):
        """None seed must work without error."""
        rngs = spawn_rngs(None, 2)
        assert len(rngs) == 2

    def test_spawn_rngs_zero_n_raises(self):
        """n < 1 must raise ValueError."""
        with pytest.raises(ValueError, match="n must be at least 1"):
            spawn_rngs(0, 0)

    def test_child_rng_count(self):
        """child_rng must return exactly n generators."""
        parent = np.random.default_rng(0)
        children = child_rng(parent, 4)
        assert len(children) == 4

    def test_child_rng_zero_n_raises(self):
        """n < 1 must raise ValueError."""
        parent = np.random.default_rng(0)
        with pytest.raises(ValueError, match="n must be at least 1"):
            child_rng(parent, 0)


class TestLoadYaml:
    """Tests for load_yaml."""

    def test_loads_dict(self, tmp_path):
        """load_yaml must return a dict from a valid YAML file."""
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.dump({"key": "value"}), encoding="utf-8")
        data = load_yaml(str(p))
        assert data["key"] == "value"

    def test_missing_file_raises(self):
        """Missing file must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_yaml("/nonexistent/path/to/file.yaml")

    def test_non_dict_yaml_raises(self, tmp_path):
        """A YAML file whose root is not a mapping must raise ValueError."""
        p = tmp_path / "list.yaml"
        p.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected a YAML mapping"):
            load_yaml(str(p))


class TestBuildPlant:
    """Tests for build_plant."""

    def test_default_plant_is_single_track_drift(self):
        """Default config must return a SingleTrackDriftPlant (vehicle_id=2)."""
        from drivelab.plant.single_track_drift import SingleTrackDriftPlant
        plant = build_plant({})
        assert isinstance(plant, SingleTrackDriftPlant)
        assert plant.vehicle_id == 2

    def test_vehicle_id_override(self):
        """vehicle_id=1 must produce a Ford Escort plant."""
        from drivelab.plant.single_track_drift import SingleTrackDriftPlant
        plant = build_plant({"vehicle_id": 1})
        assert isinstance(plant, SingleTrackDriftPlant)
        assert plant.vehicle_id == 1

    def test_unknown_plant_raises(self):
        """Unknown plant type must raise ValueError."""
        with pytest.raises(ValueError, match="Unknown plant type"):
            build_plant({"type": "spaceship"})


class TestWaypointUtils:
    """Tests for WaypointProvider and load_waypoints."""

    def test_load_waypoints_from_csv(self, tmp_path):
        """load_waypoints must parse a CSV with header."""
        csv_path = tmp_path / "wp.csv"
        csv_path.write_text("x,y,s\n0.0,0.0,0.0\n1.0,0.0,1.0\n2.0,0.0,2.0\n",
                             encoding="utf-8")
        wps = load_waypoints(str(csv_path))
        assert wps.data.shape == (3, 3)
        assert wps.columns == ["x", "y", "s"]

    def test_load_waypoints_missing_file(self):
        """Missing CSV must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_waypoints("/nonexistent/waypoints.csv")

    def test_waypoint_provider_nearest(self, simple_waypoints):
        """WaypointProvider.nearest() must find the closest waypoint."""
        from drivelab.types import AgentState
        provider = WaypointProvider(simple_waypoints)
        state = AgentState(x=simple_waypoints.col("x")[0],
                           y=simple_waypoints.col("y")[0],
                           theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        info = provider.nearest(state)
        assert info.index == 0

    def test_waypoint_provider_requires_xy(self):
        """WaypointProvider without x/y columns must raise ValueError."""
        wps = Waypoints(data=np.zeros((5, 1)), columns=["s"])
        with pytest.raises(ValueError, match="'x' and 'y' columns"):
            WaypointProvider(wps)

    def test_reset_with_state_primes_last_idx(self, simple_waypoints):
        """reset(state) must prime _last_idx so that the first delta_progress is 0."""
        from drivelab.types import AgentState
        provider = WaypointProvider(simple_waypoints)
        # Start at waypoint index 7 (away from index 0)
        idx = 7
        state = AgentState(
            x=simple_waypoints.col("x")[idx],
            y=simple_waypoints.col("y")[idx],
            theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0,
        )
        provider.reset(state)
        info = provider.nearest(state)
        assert info.delta_progress == pytest.approx(0.0, abs=1e-9)

    def test_reset_without_state_defaults_to_index_zero(self, simple_waypoints):
        """reset() with no argument must set _last_idx to 0."""
        provider = WaypointProvider(simple_waypoints)
        provider._last_idx = 5  # dirty the state
        provider.reset()
        assert provider._last_idx == 0

    def test_lap_detection_on_wraparound(self, simple_waypoints):
        """laps_completed must increment when the agent crosses start/finish."""
        from drivelab.types import AgentState

        def state_at(idx):
            return AgentState(
                x=simple_waypoints.col("x")[idx],
                y=simple_waypoints.col("y")[idx],
                theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0,
            )

        provider = WaypointProvider(simple_waypoints)
        assert provider.laps_completed == 0

        # Walk forward through all waypoints
        for i in range(len(simple_waypoints.col("x"))):
            provider.nearest(state_at(i))
        assert provider.laps_completed == 0  # not yet back at start

        # Cross start/finish back to waypoint 0
        provider.nearest(state_at(0))
        assert provider.laps_completed == 1

        # A second crossing counts as a second lap
        for i in range(1, len(simple_waypoints.col("x"))):
            provider.nearest(state_at(i))
        provider.nearest(state_at(0))
        assert provider.laps_completed == 2

    def test_lap_count_resets_on_episode_reset(self, simple_waypoints):
        """laps_completed must return to 0 after reset()."""
        from drivelab.types import AgentState

        def state_at(idx):
            return AgentState(
                x=simple_waypoints.col("x")[idx],
                y=simple_waypoints.col("y")[idx],
                theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0,
            )

        provider = WaypointProvider(simple_waypoints)
        n = len(simple_waypoints.col("x"))
        for i in range(n):
            provider.nearest(state_at(i))
        provider.nearest(state_at(0))
        assert provider.laps_completed == 1

        provider.reset(state_at(0))
        assert provider.laps_completed == 0

    def test_waypoint_cte_zero_on_centreline(self, simple_waypoints):
        """CTE must be near zero when agent is exactly on a waypoint."""
        from drivelab.types import AgentState
        provider = WaypointProvider(simple_waypoints)
        idx = 5
        state = AgentState(
            x=simple_waypoints.col("x")[idx],
            y=simple_waypoints.col("y")[idx],
            theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0,
        )
        info = provider.nearest(state)
        assert abs(info.cte) < 0.05  # within half a pixel's resolution


# ---------------------------------------------------------------------------
# build_noise_filter
# ---------------------------------------------------------------------------

class TestBuildNoiseFilter:
    """Tests for build_noise_filter — covers every noise type."""

    def _build(self, cfg):
        from drivelab.utils.config import build_noise_filter
        return build_noise_filter(cfg)

    def test_gaussian(self):
        from drivelab.sensors.noise.gaussian import GaussianNoise
        filt = self._build({"type": "gaussian", "key": "ranges", "std": 0.1})
        assert isinstance(filt, GaussianNoise)

    def test_bias_drift(self):
        from drivelab.sensors.noise.bias_drift import BiasDrift
        filt = self._build({"type": "bias_drift", "key": "ranges", "rate": 0.01})
        assert isinstance(filt, BiasDrift)

    def test_dropout(self):
        from drivelab.sensors.noise.dropout import Dropout
        filt = self._build({"type": "dropout", "key": "ranges", "prob": 0.1})
        assert isinstance(filt, Dropout)

    def test_multipath(self):
        from drivelab.sensors.noise.multipath import MultipathNoise
        filt = self._build({"type": "multipath", "key": "ranges", "prob": 0.1, "jump_std": 0.5})
        assert isinstance(filt, MultipathNoise)

    def test_quantization(self):
        from drivelab.sensors.noise.quantization import QuantizationNoise
        filt = self._build({"type": "quantization", "key": "ranges", "step_size": 0.01})
        assert isinstance(filt, QuantizationNoise)

    def test_motion_distortion(self):
        from drivelab.sensors.noise.motion_distortion import MotionDistortion
        filt = self._build({"type": "motion_distortion", "scan_period": 0.025})
        assert isinstance(filt, MotionDistortion)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown noise type"):
            self._build({"type": "unknown_noise_xyz"})


# ---------------------------------------------------------------------------
# build_sensor
# ---------------------------------------------------------------------------

class TestBuildSensor:
    """Tests for build_sensor — covers gps, depth, and unknown."""

    def _build(self, cfg):
        from drivelab.utils.config import build_sensor
        return build_sensor(cfg)

    def test_gps_sensor(self):
        from drivelab.sensors.gps import GPSSensor
        assert isinstance(self._build({"type": "gps"}), GPSSensor)

    def test_depth_sensor(self):
        from drivelab.sensors.depth import DepthSensor
        assert isinstance(
            self._build({"type": "depth", "width_px": 16, "height_px": 16, "fov_m": 5.0}),
            DepthSensor,
        )

    def test_unknown_sensor_raises(self):
        with pytest.raises(ValueError, match="Unknown sensor type"):
            self._build({"type": "camera_xyz"})


# ---------------------------------------------------------------------------
# build_reward
# ---------------------------------------------------------------------------

class TestBuildReward:
    """Tests for build_reward — unknown type branch."""

    def test_unknown_reward_raises(self):
        from drivelab.utils.config import build_reward
        with pytest.raises(ValueError, match="Unknown reward type"):
            build_reward({"type": "unknown_reward_xyz"})
