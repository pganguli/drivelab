"""Collision detection subpackage."""

from drivelab.collision.base import BaseCollisionDetector
from drivelab.collision.edt_sat import (
    EDTSATCollisionDetector,
    agent_vs_agent_matrix,
    obb_collision,
)

__all__ = [
    "BaseCollisionDetector",
    "EDTSATCollisionDetector",
    "agent_vs_agent_matrix",
    "obb_collision",
]
