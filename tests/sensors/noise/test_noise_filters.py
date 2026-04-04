"""Tests for drivelab.sensors.noise — all noise filter classes."""

import numpy as np
import pytest

from drivelab.sensors.noise.bias_drift import BiasDrift
from drivelab.sensors.noise.dropout import Dropout
from drivelab.sensors.noise.gaussian import GaussianNoise
from drivelab.sensors.noise.motion_distortion import MotionDistortion
from drivelab.sensors.noise.multipath import MultipathNoise
from drivelab.sensors.noise.quantization import QuantizationNoise
from drivelab.types import AgentState


@pytest.fixture(name="rng")
def fixture_rng() -> np.random.Generator:
    """Return a seeded RNG for deterministic tests."""
    return np.random.default_rng(0)


class TestGaussianNoise:
    """Tests for GaussianNoise."""

    def test_apply_changes_value(self, rng):
        """Gaussian noise must change the observation value."""
        filt = GaussianNoise(key="ranges", std=0.1)
        filt.reset(rng)
        obs = {"ranges": np.zeros(10)}
        result = filt.apply(obs)
        assert not np.allclose(result["ranges"], 0.0)

    def test_does_not_mutate_input(self, rng):
        """apply() must return a new dict without mutating the input."""
        filt = GaussianNoise(key="ranges", std=0.1)
        filt.reset(rng)
        original = np.zeros(10)
        obs = {"ranges": original.copy()}
        filt.apply(obs)
        np.testing.assert_array_equal(obs["ranges"], original)

    def test_missing_key_raises(self, rng):
        """apply() must raise KeyError for missing key."""
        filt = GaussianNoise(key="ranges", std=0.1)
        filt.reset(rng)
        with pytest.raises(KeyError, match="ranges"):
            filt.apply({"other": np.zeros(5)})

    def test_no_reset_raises(self):
        """apply() without reset() must raise RuntimeError."""
        filt = GaussianNoise(key="x", std=0.1)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            filt.apply({"x": np.array([1.0])})

    def test_negative_std_raises(self):
        """Negative std must raise ValueError at construction."""
        with pytest.raises(ValueError, match="std must be non-negative"):
            GaussianNoise(key="x", std=-1.0)

    def test_zero_std_is_noop(self, rng):
        """Zero std must leave the observation unchanged."""
        filt = GaussianNoise(key="x", std=0.0)
        filt.reset(rng)
        obs = {"x": np.array([3.14])}
        result = filt.apply(obs)
        assert result["x"] == pytest.approx(3.14)

    def test_noise_statistics(self, rng):
        """Repeated application should produce noise with correct std."""
        filt = GaussianNoise(key="x", std=1.0)
        filt.reset(rng)
        samples = []
        for _ in range(500):
            result = filt.apply({"x": np.array([0.0])})
            samples.append(result["x"][0])
        assert np.std(samples) == pytest.approx(1.0, rel=0.15)


class TestBiasDrift:
    """Tests for BiasDrift."""

    def test_bias_accumulates(self, rng):
        """Bias must grow over repeated calls (random walk)."""
        filt = BiasDrift(key="gyro", rate=1.0)
        filt.reset(rng)
        obs = {"gyro": np.array([0.0])}
        biases = [filt.apply(obs)["gyro"][0] for _ in range(100)]
        # Variance of random walk grows with steps
        assert np.var(biases) > 0.0

    def test_no_reset_raises(self):
        """apply() without reset() must raise RuntimeError."""
        filt = BiasDrift(key="accel", rate=0.1)
        with pytest.raises(RuntimeError, match=r"reset\(\)"):
            filt.apply({"accel": np.zeros(3)})

    def test_negative_rate_raises(self):
        """Negative rate must raise ValueError."""
        with pytest.raises(ValueError, match="rate must be non-negative"):
            BiasDrift(key="x", rate=-0.1)

    def test_zero_rate_is_noop(self, rng):
        """Zero rate must produce a fixed zero bias."""
        filt = BiasDrift(key="x", rate=0.0)
        filt.reset(rng)
        obs = {"x": np.array([5.0])}
        result = filt.apply(obs)
        for _ in range(9):
            result = filt.apply(obs)
        assert result["x"][0] == pytest.approx(5.0)


class TestDropout:
    """Tests for Dropout."""

    def test_all_dropout(self, rng):
        """dropout_prob=1.0 must zero all elements."""
        filt = Dropout(key="ranges", dropout_prob=1.0, fill_value=0.0)
        filt.reset(rng)
        obs = {"ranges": np.ones(100)}
        result = filt.apply(obs)
        np.testing.assert_array_equal(result["ranges"], 0.0)

    def test_no_dropout(self, rng):
        """dropout_prob=0.0 must leave all elements unchanged."""
        filt = Dropout(key="ranges", dropout_prob=0.0)
        filt.reset(rng)
        original = np.arange(10, dtype=float)
        result = filt.apply({"ranges": original.copy()})
        np.testing.assert_array_equal(result["ranges"], original)

    def test_invalid_prob_raises(self):
        """dropout_prob outside [0, 1] must raise ValueError."""
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            Dropout(key="x", dropout_prob=1.5)


class TestMultipathNoise:
    """Tests for MultipathNoise."""

    def test_always_jumps(self, rng):
        """prob=1.0 must always apply a jump."""
        filt = MultipathNoise(key="x", prob=1.0, jump_std=10.0)
        filt.reset(rng)
        obs = {"x": np.array([0.0])}
        result = filt.apply(obs)
        # With std=10 and prob=1, the result is unlikely to be exactly 0
        assert result["x"][0] != pytest.approx(0.0, abs=1e-6)

    def test_never_jumps(self, rng):
        """prob=0.0 must never modify the observation."""
        filt = MultipathNoise(key="x", prob=0.0, jump_std=10.0)
        filt.reset(rng)
        obs = {"x": np.array([5.0])}
        for _ in range(20):
            result = filt.apply(obs)
            assert result["x"][0] == pytest.approx(5.0)

    def test_invalid_prob_raises(self):
        """prob outside [0, 1] must raise ValueError."""
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            MultipathNoise(key="x", prob=-0.1, jump_std=1.0)


class TestQuantizationNoise:
    """Tests for QuantizationNoise."""

    def test_quantizes_to_grid(self, rng):
        """Values must be rounded to multiples of step_size."""
        filt = QuantizationNoise(key="x", step_size=0.1)
        filt.reset(rng)
        obs = {"x": np.array([0.14, 0.26, 0.35])}
        result = filt.apply(obs)
        expected = np.round(np.array([0.14, 0.26, 0.35]) / 0.1) * 0.1
        np.testing.assert_allclose(result["x"], expected, atol=1e-10)

    def test_nonpositive_step_raises(self):
        """Non-positive step_size must raise ValueError."""
        with pytest.raises(ValueError, match="step_size must be positive"):
            QuantizationNoise(key="x", step_size=0.0)


class TestMotionDistortion:
    """Tests for MotionDistortion."""

    def test_no_state_is_noop(self, rng):
        """Without state, the filter must return observation unchanged."""
        filt = MotionDistortion(scan_period=0.025)
        filt.reset(rng)
        obs = {"ranges": np.ones(10)}
        result = filt.apply(obs, state=None)
        np.testing.assert_array_equal(result["ranges"], obs["ranges"])

    def test_moving_vehicle_distorts_scan(self, rng):
        """A moving vehicle must produce a distorted scan."""
        filt = MotionDistortion(scan_period=0.025)
        filt.reset(rng)
        state = AgentState(x=0, y=0, theta=0, vx=10.0, vy=0, yaw_rate=0, steer_angle=0)
        obs = {"ranges": np.ones(10) * 5.0}
        result = filt.apply(obs, state=state)
        # The distorted scan must differ from the original
        assert not np.allclose(result["ranges"], obs["ranges"])

    def test_nonpositive_scan_period_raises(self):
        """Non-positive scan_period must raise ValueError."""
        with pytest.raises(ValueError, match="scan_period must be positive"):
            MotionDistortion(scan_period=0.0)
