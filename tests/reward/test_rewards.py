"""Tests for drivelab.reward — all reward functions."""

import numpy as np
import pytest

from drivelab.reward.base import BaseReward, CompositeReward
from drivelab.reward.clearance import ClearanceReward
from drivelab.reward.collision_penalty import CollisionPenaltyReward
from drivelab.reward.cross_track_error import CrossTrackErrorReward
from drivelab.reward.progress import ProgressReward
from drivelab.reward.speed_tracking import SpeedTrackingReward
from drivelab.types import WaypointInfo


def _wp(delta_progress=0.5, cte=0.0, progress=1.0):
    """Helper to create a WaypointInfo for tests."""
    return WaypointInfo(
        index=0, cte=cte, heading_error=0.0,
        progress=progress, delta_progress=delta_progress,
        lookahead=np.array([1.0, 0.0]),
    )


_EMPTY_OBS = {}
_ZERO_ACTION = np.zeros(2)


class TestProgressReward:
    """Tests for ProgressReward."""

    def test_forward_progress_positive(self):
        """Positive delta_progress must yield positive reward."""
        r = ProgressReward(scale=1.0)
        info = {"waypoint": _wp(delta_progress=0.5)}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) > 0

    def test_backward_progress_negative(self):
        """Negative delta_progress must yield negative reward."""
        r = ProgressReward(scale=1.0)
        info = {"waypoint": _wp(delta_progress=-0.3)}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) < 0

    def test_no_waypoint_returns_zero(self):
        """Without waypoints, reward must be 0."""
        r = ProgressReward()
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, {"waypoint": None}) == 0.0

    def test_scale_applied(self):
        """Reward must scale linearly with the scale parameter."""
        info = {"waypoint": _wp(delta_progress=1.0)}
        r2 = ProgressReward(scale=2.0)
        r1 = ProgressReward(scale=1.0)
        assert r2.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) == pytest.approx(
            2 * r1.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info)
        )

    def test_zero_scale_raises(self):
        """Zero scale must raise ValueError."""
        with pytest.raises(ValueError, match="non-zero"):
            ProgressReward(scale=0.0)


class TestCrossTrackErrorReward:
    """Tests for CrossTrackErrorReward."""

    def test_zero_cte_gives_zero(self):
        """Zero CTE must give zero penalty."""
        r = CrossTrackErrorReward(scale=1.0)
        info = {"waypoint": _wp(cte=0.0)}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) == pytest.approx(0.0)

    def test_nonzero_cte_gives_negative(self):
        """Nonzero CTE must give a negative penalty."""
        r = CrossTrackErrorReward(scale=1.0)
        info = {"waypoint": _wp(cte=1.0)}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) < 0

    def test_cte_symmetric(self):
        """Penalty must be the same for +cte and -cte (quadratic)."""
        r = CrossTrackErrorReward(scale=1.0)
        info_pos = {"waypoint": _wp(cte=0.5)}
        info_neg = {"waypoint": _wp(cte=-0.5)}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info_pos) == pytest.approx(
            r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info_neg)
        )

    def test_nonpositive_scale_raises(self):
        """Non-positive scale must raise ValueError."""
        with pytest.raises(ValueError, match="scale must be positive"):
            CrossTrackErrorReward(scale=0.0)

    def test_no_waypoint_returns_zero(self):
        """When waypoint is None, CTE reward must be 0.0."""
        r = CrossTrackErrorReward(scale=1.0)
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, {"waypoint": None}) == 0.0


class TestClearanceReward:
    """Tests for ClearanceReward."""

    def test_ample_clearance_zero_reward(self):
        """Well above min_clearance must give zero reward."""
        r = ClearanceReward(scale=1.0, min_clearance=0.2)
        info = {"clearance": 1.0}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) == pytest.approx(0.0)

    def test_below_threshold_negative(self):
        """Clearance below threshold must give negative penalty."""
        r = ClearanceReward(scale=1.0, min_clearance=0.2)
        info = {"clearance": 0.1}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) < 0

    def test_at_threshold_zero(self):
        """Clearance exactly at threshold must give zero reward."""
        r = ClearanceReward(scale=1.0, min_clearance=0.2)
        info = {"clearance": 0.2}
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) == pytest.approx(0.0)

    def test_nonpositive_scale_raises(self):
        """Non-positive scale must raise ValueError."""
        with pytest.raises(ValueError, match="scale must be positive"):
            ClearanceReward(scale=0.0)

    def test_nonpositive_min_clearance_raises(self):
        """Non-positive min_clearance must raise ValueError."""
        with pytest.raises(ValueError, match="min_clearance must be positive"):
            ClearanceReward(min_clearance=0.0)


class TestCollisionPenaltyReward:
    """Tests for CollisionPenaltyReward."""

    def test_no_collision_zero(self):
        """No collision must give zero reward."""
        r = CollisionPenaltyReward(scale=5.0)
        assert r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, {"collision": False}) == 0.0

    def test_collision_gives_penalty(self):
        """Collision must give a negative penalty equal to -scale."""
        r = CollisionPenaltyReward(scale=5.0)
        penalty = r.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, {"collision": True})
        assert penalty == pytest.approx(-5.0)

    def test_nonpositive_scale_raises(self):
        """Non-positive scale must raise ValueError."""
        with pytest.raises(ValueError, match="scale must be positive"):
            CollisionPenaltyReward(scale=0.0)


class TestSpeedTrackingReward:
    """Tests for SpeedTrackingReward."""

    def test_at_reference_speed_zero_penalty(self):
        """Speed at exactly v_ref must give zero penalty."""
        r = SpeedTrackingReward(default_v_ref=5.0, scale=1.0)
        info = {"speed": 5.0, "waypoint": None}
        obs = {}
        assert r.compute(obs, _ZERO_ACTION, obs, info) == pytest.approx(0.0)

    def test_off_speed_negative(self):
        """Speed deviating from v_ref must give negative penalty."""
        r = SpeedTrackingReward(default_v_ref=5.0, scale=1.0)
        info = {"speed": 3.0, "waypoint": None}
        obs = {}
        penalty = r.compute(obs, _ZERO_ACTION, obs, info)
        assert penalty == pytest.approx(-(5.0 - 3.0) ** 2)

    def test_negative_v_ref_raises(self):
        """Negative default_v_ref must raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            SpeedTrackingReward(default_v_ref=-1.0)

    def test_zero_scale_raises(self):
        """Non-positive scale must raise ValueError."""
        with pytest.raises(ValueError, match="scale must be positive"):
            SpeedTrackingReward(scale=0.0)

    def test_obs_speed_key_used_when_present(self):
        """When obs_speed_key is set and key is in next_obs, use it."""
        r = SpeedTrackingReward(default_v_ref=5.0, scale=1.0, obs_speed_key="speed")
        next_obs = {"speed": 5.0}
        info = {"waypoint": None}
        assert r.compute({}, _ZERO_ACTION, next_obs, info) == pytest.approx(0.0)

    def test_waypoint_v_ref_overrides_default(self):
        """When info['waypoint'] has a v_ref attribute, it must override the default."""
        class _FakeWP:
            v_ref = 8.0

        r = SpeedTrackingReward(default_v_ref=5.0, scale=1.0)
        info = {"speed": 8.0, "waypoint": _FakeWP()}
        # speed matches waypoint v_ref → zero penalty
        assert r.compute({}, _ZERO_ACTION, {}, info) == pytest.approx(0.0)


class TestCompositeReward:
    """Tests for CompositeReward."""

    def test_sum_of_components(self):
        """CompositeReward must return the weighted sum of components."""
        r1 = ProgressReward(scale=1.0)
        r2 = CollisionPenaltyReward(scale=2.0)
        composite = CompositeReward([(r1, 1.0), (r2, 0.5)])
        info = {"waypoint": _wp(delta_progress=1.0), "collision": True}
        result = composite.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info)
        expected = 1.0 * r1.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info) + \
                   0.5 * r2.compute(_EMPTY_OBS, _ZERO_ACTION, _EMPTY_OBS, info)
        assert result == pytest.approx(expected)

    def test_empty_components_raises(self):
        """Empty component list must raise ValueError."""
        with pytest.raises(ValueError, match="at least one component"):
            CompositeReward([])

    def test_non_reward_component_raises(self):
        """Component that is not a BaseReward must raise TypeError."""
        with pytest.raises(TypeError, match="BaseReward"):
            CompositeReward([("not_a_reward", 1.0)])

    def test_non_tuple_component_raises(self):
        """A component that is not a (reward, scale) tuple must raise ValueError."""
        with pytest.raises(ValueError, match="tuple"):
            CompositeReward(["not_a_tuple"])

    def test_non_number_scale_raises(self):
        """A scale that is not a number must raise TypeError."""
        with pytest.raises(TypeError, match="scale must be a number"):
            CompositeReward([(ProgressReward(), "not_a_number")])

    def test_on_reset_forwarded(self):
        """on_reset() must be forwarded to all sub-rewards."""
        called = []

        class TrackingReward(BaseReward):
            """A test reward that records when on_reset is called."""
            def on_reset(self, obs, info):
                called.append(True)
            def compute(self, obs, action, next_obs, info):
                return 0.0

        composite = CompositeReward([(TrackingReward(), 1.0),
                                     (TrackingReward(), 1.0)])
        composite.on_reset({}, {})
        assert len(called) == 2
