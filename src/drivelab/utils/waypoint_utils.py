"""Waypoint loading and nearest-waypoint tracking.

:class:`WaypointProvider` computes per-step :class:`~drivelab.types.WaypointInfo`
by finding the nearest waypoint to the current agent position using a
``scipy.spatial.KDTree`` for O(log N) queries.
"""

import os

import numpy as np
from scipy.spatial import KDTree

from drivelab.types import AgentState, WaypointInfo, Waypoints


def _detect_delimiter(path: str) -> str:
    """Return the field delimiter inferred from the file extension."""
    return "\t" if path.lower().endswith(".tsv") else ","


def load_waypoints(csv_path: str, columns: list | None = None) -> Waypoints:
    """Load waypoints from a CSV or TSV file.

    The first row is treated as a header if ``columns`` is ``None``.
    ``.tsv`` files are parsed with a tab delimiter; all other files use
    a comma delimiter.

    Args:
        csv_path: Path to the CSV/TSV file.
        columns:  Explicit column names.  If ``None``, the header row is used.

    Returns:
        :class:`~drivelab.types.Waypoints` instance.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError:        If the file cannot be parsed.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Waypoints CSV not found: {csv_path}")

    delimiter = _detect_delimiter(csv_path)

    try:
        if columns is not None:
            # Peek at the first line; skip it if it looks like a header
            # (i.e. cannot be fully parsed as floats).
            with open(csv_path, encoding="utf-8") as fh:
                first_line = fh.readline().strip()
            try:
                [float(v) for v in first_line.split(delimiter)]
                skip = 0
            except ValueError:
                skip = 1
            data = np.loadtxt(csv_path, delimiter=delimiter, dtype=np.float64, skiprows=skip)
            col_names = list(columns)
        else:
            with open(csv_path, encoding="utf-8") as fh:
                header = fh.readline().strip().lstrip("#").strip()
            col_names = [c.strip() for c in header.split(delimiter)]
            data = np.loadtxt(csv_path, delimiter=delimiter, dtype=np.float64, skiprows=1)
    except Exception as exc:
        raise ValueError(f"Failed to parse waypoints file '{csv_path}': {exc}") from exc

    if data.ndim == 1:
        data = data.reshape(1, -1)

    return Waypoints(data=data, columns=col_names)


class WaypointProvider:
    """Tracks the nearest waypoint and computes per-step :class:`~drivelab.types.WaypointInfo`.

    Args:
        waypoints:         Loaded waypoint sequence.
        lookahead_dist:    Arc-length look-ahead distance in metres (default ``2.0``).

    Raises:
        ValueError: If the waypoints do not have ``"x"`` and ``"y"`` columns.
    """

    def __init__(
        self,
        waypoints: Waypoints,
        lookahead_dist: float = 2.0,
    ) -> None:
        """Validate columns and precompute arc-length array."""
        if "x" not in waypoints.columns or "y" not in waypoints.columns:
            raise ValueError(
                f"Waypoints must have at least 'x' and 'y' columns. Got: {waypoints.columns}"
            )
        self.waypoints = waypoints
        self.lookahead_dist = lookahead_dist
        self._xs = waypoints.col("x")
        self._ys = waypoints.col("y")
        self._arc = self._compute_arc_length()
        self._kdtree = KDTree(np.stack([self._xs, self._ys], axis=-1))
        self._last_idx: int = 0
        self._laps: int = 0

    def _compute_arc_length(self) -> np.ndarray:
        """Compute cumulative arc-length along the waypoint sequence.

        Returns:
            1-D array of shape ``(N,)`` with ``arc[0] = 0``.
        """
        diffs = np.diff(np.stack([self._xs, self._ys], axis=-1), axis=0)  # (N-1, 2)
        seg_lengths = np.linalg.norm(diffs, axis=-1)  # (N-1,)
        return np.concatenate([[0.0], np.cumsum(seg_lengths)])

    def nearest(self, state: AgentState) -> WaypointInfo:
        """Find the nearest waypoint and return tracking info.

        Uses a ``scipy.spatial.KDTree`` for O(log N) nearest-neighbour lookup.
        ``_last_idx`` is stored solely for ``delta_progress`` computation,
        not to prune the search window.

        Args:
            state: Current agent state.

        Returns:
            :class:`~drivelab.types.WaypointInfo` for the current step.
        """
        _, idx = self._kdtree.query([state.x, state.y])
        idx = int(idx)

        # --- Cross-track error (signed) ------------------------------------
        # Vector from waypoint[idx] to waypoint[idx+1] (track tangent)
        n = len(self._xs)
        next_idx = (idx + 1) % n
        tx = self._xs[next_idx] - self._xs[idx]
        ty = self._ys[next_idx] - self._ys[idx]
        seg_len = float(np.sqrt(tx**2 + ty**2))
        if seg_len > 1e-9:
            tx /= seg_len
            ty /= seg_len
        else:
            tx, ty = 1.0, 0.0

        # Left-normal of the tangent (positive = left of path)
        nx, ny = -ty, tx
        dx = state.x - self._xs[idx]
        dy = state.y - self._ys[idx]
        cte = float(dx * nx + dy * ny)

        # --- Heading error -------------------------------------------------
        track_heading = float(np.arctan2(ty, tx))
        heading_error = float(
            np.arctan2(
                np.sin(state.theta - track_heading),
                np.cos(state.theta - track_heading),
            )
        )

        # --- Progress -------------------------------------------------------
        progress = float(self._arc[idx])
        delta_progress = float(self._arc[idx] - self._arc[self._last_idx])
        # Handle loop wrap-around (closed track): a large negative raw delta
        # means the agent crossed the start/finish line forward.
        if delta_progress < -self._arc[-1] / 2:
            delta_progress += float(self._arc[-1])
            self._laps += 1

        # --- Look-ahead point -----------------------------------------------
        target_arc = self._arc[idx] + self.lookahead_dist
        lookahead_idx = int(np.searchsorted(self._arc, target_arc % (self._arc[-1] + 1e-9)))
        lookahead_idx = min(lookahead_idx, n - 1)
        lookahead = np.array([self._xs[lookahead_idx], self._ys[lookahead_idx]], dtype=np.float64)

        self._last_idx = idx
        return WaypointInfo(
            index=idx,
            cte=cte,
            heading_error=heading_error,
            progress=progress,
            delta_progress=delta_progress,
            lookahead=lookahead,
        )

    @property
    def laps_completed(self) -> int:
        """Number of full laps completed in the current episode."""
        return self._laps

    def reset(self, state: AgentState | None = None) -> None:
        """Reset the internal trackers (call at episode start).

        Args:
            state: If provided, the start state is used to prime ``_last_idx``
                   to the nearest waypoint so that the first ``delta_progress``
                   after reset is always ``0.0`` regardless of where on the
                   track the episode begins.  When ``None``, falls back to
                   index ``0``.
        """
        if state is not None:
            _, idx = self._kdtree.query([state.x, state.y])
            self._last_idx = int(idx)
        else:
            self._last_idx = 0
        self._laps = 0
