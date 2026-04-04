"""Tests for drivelab.collision.edt_sat — EDT+SAT collision detector."""

import numpy as np
import pytest

from drivelab.collision.edt_sat import (
    EDTSATCollisionDetector,
    agent_vs_agent_matrix,
    obb_collision,
)
from drivelab.types import AgentState


@pytest.fixture(name="detector")
def fixture_detector(loaded_map):
    """Return an EDTSATCollisionDetector loaded with the simple test map."""
    det = EDTSATCollisionDetector(half_l=0.1, half_w=0.05)
    det.load_map(loaded_map)
    return det


class TestOBBCollision:
    """Tests for the SAT/OBB obb_collision function."""

    def test_identical_boxes_collide(self):
        """Two identical boxes must be in collision."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        assert obb_collision(state, state, 1.0, 0.5) is True

    def test_far_apart_boxes_no_collision(self):
        """Boxes 100 m apart must not collide."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=100, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        assert obb_collision(a, b, 1.0, 0.5) is False

    def test_touching_boxes_collide(self):
        """Boxes placed exactly adjacent must collide (touching = overlapping)."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=2.0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        # half_l=1.0 each → front of a at x=1, rear of b at x=1 → touching
        assert obb_collision(a, b, 1.0, 0.5) is True

    def test_just_separated(self):
        """Boxes 2.01*half_l apart longitudinally must not collide."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=2.01, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        assert obb_collision(a, b, 1.0, 0.5) is False

    def test_rotated_overlap(self):
        """Two rotated overlapping boxes must be detected as colliding."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=0.5, y=0.0, theta=np.pi / 4,
                       vx=0, vy=0, yaw_rate=0, steer_angle=0)
        assert obb_collision(a, b, 1.0, 0.5) is True


class TestAgentVsAgentMatrix:
    """Tests for agent_vs_agent_matrix."""

    def test_single_agent_no_collision(self):
        """Single-agent matrix must be all False."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        mat = agent_vs_agent_matrix([state], 1.0, 0.5)
        assert mat.shape == (1, 1)
        assert not mat[0, 0]

    def test_symmetric_matrix(self):
        """Collision matrix must be symmetric."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=1.5, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        mat = agent_vs_agent_matrix([a, b], 1.0, 0.5)
        assert mat[0, 1] == mat[1, 0]

    def test_diagonal_always_false(self):
        """Diagonal (self-collision) must always be False."""
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        mat = agent_vs_agent_matrix([state, state], 1.0, 0.5)
        assert not mat[0, 0]
        assert not mat[1, 1]


class TestEDTSATCollisionDetector:
    """Tests for EDTSATCollisionDetector."""

    def test_clearance_in_open_space(self, detector):
        """clearance() must be positive in free space."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        assert detector.clearance(state) > 0.0

    def test_boundary_collision_in_open_space(self, detector):
        """agent_vs_boundary() must be False in free space."""
        state = AgentState(x=1.2, y=1.2, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        assert not detector.agent_vs_boundary(state)

    def test_boundary_collision_in_wall(self, detector):
        """agent_vs_boundary() must be True when inside a wall."""
        # Origin (0.0, 0.0) is at the border
        state = AgentState(x=0.0, y=0.0, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        # With half_l=0.1 and half_w=0.05, sample points include (0,0)
        # which is on the border wall → clearance < 0
        assert detector.agent_vs_boundary(state)

    def test_invalid_half_l_raises(self):
        """Non-positive half_l must raise ValueError."""
        with pytest.raises(ValueError, match="half_l must be positive"):
            EDTSATCollisionDetector(half_l=0.0, half_w=0.1)

    def test_no_map_raises(self):
        """Queries without load_map() must raise RuntimeError."""
        det = EDTSATCollisionDetector(half_l=0.1, half_w=0.05)
        state = AgentState(x=0, y=0, theta=0, vx=0, vy=0,
                           yaw_rate=0, steer_angle=0)
        with pytest.raises(RuntimeError, match=r"load_map\(\)"):
            det.clearance(state)

    def test_invalid_half_w_raises(self):
        """Non-positive half_w must raise ValueError."""
        with pytest.raises(ValueError, match="half_w must be positive"):
            EDTSATCollisionDetector(half_l=0.1, half_w=0.0)

    def test_detector_agent_vs_agent_matrix(self, detector):
        """EDTSATCollisionDetector.agent_vs_agent_matrix must delegate correctly."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=100, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        mat = detector.agent_vs_agent_matrix([a, b])
        assert mat.shape == (2, 2)
        assert not mat[0, 1]  # far apart — no collision


class TestOBBCollisionSATReverseAxis:
    """Additional SAT axis test — box b is behind box a."""

    def test_b_behind_a_no_collision(self):
        """obb_collision must return False when b is far behind a (hits the second SAT branch)."""
        a = AgentState(x=0, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        b = AgentState(x=-100, y=0, theta=0, vx=0, vy=0, yaw_rate=0, steer_angle=0)
        # b is 100 m behind a; SAT should find a separating axis where max(proj_b) < min(proj_a)
        assert obb_collision(a, b, 1.0, 0.5) is False
