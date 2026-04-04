"""Primary collision detector: EDT boundary check + SAT/OBB agent-agent check.

Two sub-problems with different optimal algorithms:

* **Agent vs. map boundary** — Euclidean Distance Transform (EDT).
  O(1) per agent per step; EDT is precomputed once at map load.

* **Agent vs. agent** — Separating Axis Theorem (SAT) for oriented bounding
  boxes (OBB).  Broad-phase AABB distance culling avoids O(N²) SAT calls
  in sparse traffic.

EDT differentiability note
--------------------------
The EDT is a precomputed NumPy array; ``scipy.distance_transform_edt`` does not
support autodiff.  For offline MPC or trajectory optimisation, numerical
gradients can be computed with ``np.gradient(edt)``.  For JAX-based planners,
precompute the EDT as a ``jnp`` array and use bilinear interpolation.
"""

import math

import numba
import numpy as np

from drivelab.collision.base import BaseCollisionDetector
from drivelab.types import AgentState
from drivelab.world.base import BaseMap

# Number of sample points per vehicle (corners + edge midpoints)
_N_SAMPLE_POINTS = 8


@numba.njit(cache=True)
def _vehicle_sample_points(
    x: float,
    y: float,
    theta: float,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    """Return ``_N_SAMPLE_POINTS`` sample points on the vehicle bounding box.

    Returns the 4 corners and 4 edge midpoints of the oriented bounding box,
    transformed to world frame.  Used for EDT clearance queries.

    Args:
        x:      World-frame x position in metres.
        y:      World-frame y position in metres.
        theta:  Heading angle in radians.
        half_l: Half-length of the bounding box in metres.
        half_w: Half-width of the bounding box in metres.

    Returns:
        Array of shape ``(_N_SAMPLE_POINTS, 2)`` with ``(x, y)`` world-frame
        coordinates.
    """
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # Local-frame offsets: (lx, ly) pairs for each of the _N_SAMPLE_POINTS points.
    # Order: front-right, front-left, rear-left, rear-right,
    #        front-mid, rear-mid, right-mid, left-mid.
    lxs = ( half_l,  half_l, -half_l, -half_l,  half_l, -half_l,    0.0,    0.0)
    lys = ( half_w, -half_w, -half_w,  half_w,     0.0,     0.0,  half_w, -half_w)

    pts = np.empty((_N_SAMPLE_POINTS, 2), dtype=np.float64)
    for i in range(_N_SAMPLE_POINTS):
        lx = lxs[i]
        ly = lys[i]
        pts[i, 0] = x + lx * cos_t - ly * sin_t
        pts[i, 1] = y + lx * sin_t + ly * cos_t
    return pts


def _obb_corners(state: AgentState, half_l: float, half_w: float) -> np.ndarray:
    """Return the 4 corners of the oriented bounding box in world frame.

    Args:
        state:  Agent state providing position and heading.
        half_l: Half-length of the bounding box in metres.
        half_w: Half-width of the bounding box in metres.

    Returns:
        Array of shape ``(4, 2)``.
    """
    cos_t = np.cos(state.theta)
    sin_t = np.sin(state.theta)
    centre = np.array([state.x, state.y])
    ax_long = np.array([cos_t, sin_t])    # longitudinal axis
    ax_lat  = np.array([-sin_t, cos_t])  # lateral axis
    return np.array([
        centre + half_l * ax_long + half_w * ax_lat,
        centre + half_l * ax_long - half_w * ax_lat,
        centre - half_l * ax_long - half_w * ax_lat,
        centre - half_l * ax_long + half_w * ax_lat,
    ])


def _obb_axes(theta: float) -> np.ndarray:
    """Return the 2 separating-axis candidates for a box at heading ``theta``.

    Args:
        theta: Heading angle in radians.

    Returns:
        Array of shape ``(2, 2)`` — longitudinal and lateral unit vectors.
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    return np.array([[cos_t, sin_t], [-sin_t, cos_t]])


def obb_collision(
    a: AgentState,
    b: AgentState,
    half_l: float,
    half_w: float,
) -> bool:
    """Separating Axis Theorem test for two identical oriented bounding boxes.

    Tests exactly 4 axes (2 from each box).  O(1) — no loops over vertices
    beyond the 4 separating axis candidates.

    Args:
        a:      State of the first agent.
        b:      State of the second agent.
        half_l: Half-length of the bounding box (same for both agents).
        half_w: Half-width of the bounding box (same for both agents).

    Returns:
        ``True`` if the two bounding boxes overlap.
    """
    ca = _obb_corners(a, half_l, half_w)
    cb = _obb_corners(b, half_l, half_w)

    for theta in (a.theta, b.theta):
        for axis in _obb_axes(theta):
            proj_a = ca @ axis
            proj_b = cb @ axis
            if float(np.max(proj_a)) < float(np.min(proj_b)):
                return False
            if float(np.max(proj_b)) < float(np.min(proj_a)):
                return False
    return True


def agent_vs_agent_matrix(
    states: list,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    """Compute the full symmetric collision matrix for N agents.

    Uses AABB broad-phase to skip pairs that are clearly separated before
    running the more expensive SAT/OBB narrow-phase test.

    Args:
        states: List of :class:`~drivelab.types.AgentState`.
        half_l: Half-length of each bounding box in metres.
        half_w: Half-width of each bounding box in metres.

    Returns:
        Boolean ``(N, N)`` array.  ``result[i, j]`` is ``True`` iff
        agents ``i`` and ``j`` are in collision.  Diagonal is always ``False``.
    """
    n_agents = len(states)
    result = np.zeros((n_agents, n_agents), dtype=bool)
    if n_agents < 2:
        return result

    centres = np.array([[s.x, s.y] for s in states])  # (N, 2)
    dists = np.linalg.norm(
        centres[:, None, :] - centres[None, :, :], axis=-1
    )  # (N, N)
    diagonal_bbox = 2.0 * float(np.sqrt(half_l ** 2 + half_w ** 2))

    candidate_i, candidate_j = np.where(
        (dists < diagonal_bbox) & ~np.eye(n_agents, dtype=bool)
    )
    for idx_i, idx_j in zip(candidate_i, candidate_j, strict=False):
        if idx_i < idx_j:
            hit = obb_collision(states[idx_i], states[idx_j], half_l, half_w)
            result[idx_i, idx_j] = hit
            result[idx_j, idx_i] = hit

    return result


class EDTSATCollisionDetector(BaseCollisionDetector):
    """Primary collision detector using EDT (boundary) and SAT/OBB (agent-agent).

    Args:
        half_l: Half-length of the vehicle bounding box in metres.
        half_w: Half-width of the vehicle bounding box in metres.

    Raises:
        ValueError: If ``half_l`` or ``half_w`` are not positive.
    """

    def __init__(self, half_l: float, half_w: float) -> None:
        """Initialise with vehicle bounding-box dimensions."""
        if half_l <= 0:
            raise ValueError(f"half_l must be positive, got {half_l}")
        if half_w <= 0:
            raise ValueError(f"half_w must be positive, got {half_w}")
        self.half_l = half_l
        self.half_w = half_w
        self._map: BaseMap | None = None

    def load_map(self, world_map: BaseMap) -> None:
        """Cache a reference to the map (and its EDT) for collision queries.

        Args:
            world_map: Active map instance with a precomputed :attr:`~BaseMap.edt`.
        """
        self._map = world_map

    def _assert_map(self) -> None:
        """Raise RuntimeError if load_map() has not been called."""
        if self._map is None:
            raise RuntimeError(
                "EDTSATCollisionDetector.load_map() must be called before "
                "any collision query."
            )

    def clearance(self, state: AgentState) -> float:
        """Return the minimum clearance from any vehicle sample point to the nearest wall.

        Positive → clear, zero → touching, negative → inside wall (collision).

        Args:
            state: Current agent state.

        Returns:
            Signed clearance in metres.

        Raises:
            RuntimeError: If :meth:`load_map` has not been called.
        """
        self._assert_map()
        pts = _vehicle_sample_points(state.x, state.y, state.theta, self.half_l, self.half_w)
        return float(self._map.clearance_at_batch(pts).min())  # type: ignore[union-attr]

    def agent_vs_boundary(self, state: AgentState) -> bool:
        """Return ``True`` if the vehicle is colliding with the map boundary.

        Args:
            state: Current agent state.

        Returns:
            ``True`` if clearance <= 0 (touching or inside a wall).

        Raises:
            RuntimeError: If :meth:`load_map` has not been called.
        """
        return self.clearance(state) <= 0.0

    def agent_vs_agent_matrix(self, states: list) -> np.ndarray:
        """Compute pairwise SAT/OBB collision matrix for all agents.

        Uses ``self.half_l`` and ``self.half_w`` stored on the detector.

        Args:
            states: List of agent states.

        Returns:
            Boolean ``(N, N)`` collision matrix.
        """
        return agent_vs_agent_matrix(states, self.half_l, self.half_w)
