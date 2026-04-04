"""ROS occupancy-grid map backend.

Loads a ``map.yaml`` + ``<image>.png`` pair in the standard ROS ``map_server``
format.  The Euclidean Distance Transform (EDT) is precomputed once at load
time and cached for O(1) clearance queries.

YAML schema
-----------
::

    image:           spa.png        # relative to YAML location
    resolution:      0.05           # m/pixel
    origin:          [-10.0, -5.0, 0.0]   # [x, y, theta] bottom-left pixel
    negate:          0              # 0=white-is-free, 1=black-is-free
    occupied_thresh: 0.65
    free_thresh:     0.196

    # drivelab extensions:
    start_poses: [[0.0, 0.0, 0.0], [5.0, 0.0, 1.57]]   # list of [x, y, theta]
    track_width: 2.0
"""

import os
from typing import cast

import imageio.v3 as iio  # type: ignore[import-untyped]
import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

from drivelab.world.base import BaseMap

_REQUIRED_KEYS = {"image", "resolution", "origin", "negate", "occupied_thresh", "free_thresh"}


class PNGYAMLMap(BaseMap):
    """Map backend for the ROS ``map_server`` PNG+YAML format.

    Usage::

        m = PNGYAMLMap()
        m.load("maps/Spa/Spa_map.yaml")
        row, col = m.world_to_map(0.0, 0.0)
        clearance = m.edt[row, col]

    Attributes:
        resolution:   Metres per pixel.
        origin:       ``[x, y, theta]`` of the bottom-left pixel, world frame.
        occupancy:    Boolean array ``(H, W)`` — ``True`` = occupied.
        edt:          Float array ``(H, W)`` — Euclidean distance to nearest
                      occupied cell in metres, precomputed at load.
        track_width:  Nominal track width in metres (from YAML extension).
    """

    def __init__(self) -> None:
        """Initialise an unloaded map; call :meth:`load` before use."""
        self.resolution: float = 1.0
        self.origin: np.ndarray = np.zeros(3, dtype=np.float64)
        self.occupancy: np.ndarray = np.zeros((1, 1), dtype=bool)
        self.edt: np.ndarray = np.zeros((1, 1), dtype=np.float64)
        self.edt_px: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self.track_width: float = 0.0
        self._start_poses: list = []
        self._rgb: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self._loaded: bool = False

    def load(self, source: str) -> None:
        """Load a map from a ROS YAML descriptor.

        Args:
            source: Path to the ``.yaml`` file.

        Raises:
            FileNotFoundError: If the YAML or PNG file does not exist.
            ValueError:        If required YAML keys are missing or values are invalid.
        """
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Map YAML not found: {source}")

        with open(source, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        missing = _REQUIRED_KEYS - set(cfg.keys())
        if missing:
            raise ValueError(f"Map YAML is missing required keys: {sorted(missing)}")

        png_path = os.path.join(os.path.dirname(source), cfg["image"])
        if not os.path.isfile(png_path):
            raise FileNotFoundError(f"Map image not found: {png_path}")

        img = iio.imread(png_path)
        if img.ndim == 3:
            img = img[..., 0]  # use first channel for colour PNGs
        elif img.ndim != 2:
            raise ValueError(f"Expected 2-D image after channel selection, got shape {img.shape}")

        # ROS convention: pixel value encodes free probability (255=free, 0=occupied).
        # negate=0 (default): bright=free → invert to get occupancy probability.
        # negate=1:           bright=occupied → use directly.
        occ_float = img.astype(np.float64) / 255.0
        if not cfg["negate"]:
            occ_float = 1.0 - occ_float

        self.resolution = float(cfg["resolution"])
        if self.resolution <= 0:
            raise ValueError(f"Map resolution must be positive, got {self.resolution}")

        origin_raw = cfg["origin"]
        if len(origin_raw) != 3:
            raise ValueError(f"Map origin must have 3 elements [x, y, theta], got {origin_raw}")
        self.origin = np.array(origin_raw, dtype=np.float64)

        occupied_thresh = float(cfg["occupied_thresh"])
        self.occupancy = occ_float > occupied_thresh

        # Precompute EDT: O(pixels), typically < 1 s.  Cached for the episode.
        edt_raw = cast(np.ndarray, distance_transform_edt(~self.occupancy))
        self.edt = edt_raw * self.resolution
        # Pixel-space EDT (float32) for the sphere-tracing LiDAR kernel.
        # float32 halves memory bandwidth vs float64 during raycasting.
        self.edt_px = edt_raw.astype(np.float32)

        if "start_poses" in cfg:
            # Primary format: list of [x, y, theta] lists.
            self._start_poses = [np.array(p, dtype=np.float64) for p in cfg["start_poses"]]
        elif "start_pose" in cfg:
            # Legacy singular form — kept for maps not yet regenerated.
            self._start_poses = [np.array(cfg["start_pose"], dtype=np.float64)]
        else:
            self._start_poses = []
        self.track_width = float(cfg.get("track_width", 0.0))

        # Pre-compute the RGB rendering — map is static so this never changes
        grey = (~self.occupancy).astype(np.uint8) * 255
        self._rgb: np.ndarray = np.stack([grey, grey, grey], axis=-1)

        self._loaded = True

    def _assert_loaded(self) -> None:
        """Raise RuntimeError if the map has not been loaded yet."""
        if not self._loaded:
            raise RuntimeError("Map has not been loaded.  Call load() before using the map.")

    def clearance_at_batch(self, pts: np.ndarray) -> np.ndarray:
        """Vectorised EDT lookup for a batch of world positions.

        Args:
            pts: Array of shape ``(N, 2)`` containing ``(x, y)`` world coords.

        Returns:
            Array of shape ``(N,)`` with distances in metres.

        Raises:
            RuntimeError: If the map has not been loaded.
        """
        self._assert_loaded()
        h, w = self.edt.shape
        xs = pts[:, 0]
        ys = pts[:, 1]
        cols = np.clip(((xs - self.origin[0]) / self.resolution).astype(np.intp), 0, w - 1)
        rows = np.clip((h - 1 - (ys - self.origin[1]) / self.resolution).astype(np.intp), 0, h - 1)
        return self.edt[rows, cols]

    def world_to_map(self, x: float, y: float) -> tuple:
        """Convert world coordinates (m) to pixel indices ``(row, col)``.

        Row 0 is the top of the array (most-positive y in image convention).
        Coordinates outside the map bounds are clamped.

        Args:
            x: World x-coordinate in metres.
            y: World y-coordinate in metres.

        Returns:
            ``(row, col)`` as a tuple of integers.

        Raises:
            RuntimeError: If the map has not been loaded.
        """
        self._assert_loaded()
        h, w = self.occupancy.shape
        col = int((x - self.origin[0]) / self.resolution)
        row = h - 1 - int((y - self.origin[1]) / self.resolution)
        row = int(np.clip(row, 0, h - 1))
        col = int(np.clip(col, 0, w - 1))
        return row, col

    def map_to_world(self, row: int, col: int) -> tuple:
        """Convert pixel indices ``(row, col)`` to world coordinates (m).

        Args:
            row: Pixel row (0 = top of array).
            col: Pixel column.

        Returns:
            ``(x, y)`` world coordinates in metres.

        Raises:
            RuntimeError: If the map has not been loaded.
        """
        self._assert_loaded()
        h, _ = self.occupancy.shape
        x = self.origin[0] + col * self.resolution
        y = self.origin[1] + (h - 1 - row) * self.resolution
        return float(x), float(y)

    def start_poses(self) -> list:
        """Return valid spawn poses.

        Returns:
            List of :class:`numpy.ndarray` of shape ``(3,)``
            each containing ``[x, y, theta]``.

        Raises:
            RuntimeError: If the map has not been loaded.
        """
        self._assert_loaded()
        return list(self._start_poses)

    def as_rgb(self) -> np.ndarray:
        """Return the occupancy grid as an RGB image for rendering.

        Free cells are white; occupied cells are black.  The result is
        pre-computed at load time and returned directly (no allocation).

        Returns:
            Uint8 RGB array of shape ``(H, W, 3)``.

        Raises:
            RuntimeError: If the map has not been loaded.
        """
        self._assert_loaded()
        return self._rgb

