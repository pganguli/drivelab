"""Map generation tool: SVG/PNG → ROS YAML map.

Converts a hand-drawn or procedurally-generated PNG track image into the
ROS ``map_server`` YAML format expected by :class:`~drivelab.world.png_yaml_map.PNGYAMLMap`.

Usage (CLI)::

    python -m drivelab.tools.make_map --input track.png --output maps/track.yaml
    python -m drivelab.tools.make_map --input track.svg --output maps/track.yaml

Programmatic use::

    from drivelab.tools.make_map import png_to_ros_yaml
    png_to_ros_yaml("track.png", "maps/track.yaml", resolution=0.05)
"""

import argparse
import os

import imageio.v3 as iio  # type: ignore[import-untyped]
import numpy as np
import yaml


def png_to_ros_yaml(
    input_path: str,
    output_yaml: str,
    resolution: float = 0.05,
    origin: list | None = None,
    negate: int = 0,
    occupied_thresh: float = 0.65,
    free_thresh: float = 0.196,
    start_poses: list | None = None,
    track_width: float = 0.0,
) -> None:
    """Convert a PNG image to a ROS occupancy-grid YAML descriptor.

    The PNG is copied alongside the output YAML.  The YAML references the PNG
    by relative path so the pair can be relocated together.

    Args:
        input_path:      Path to the source PNG (must be 8-bit greyscale or RGB).
        output_yaml:     Path for the output ``.yaml`` file.
        resolution:      Metres per pixel (default ``0.05``).
        origin:          ``[x, y, theta]`` of the bottom-left pixel in world frame.
                         Defaults to ``[0.0, 0.0, 0.0]``.
        negate:          ``0`` → white = free; ``1`` → black = free.
        occupied_thresh: Normalised pixel threshold above which a cell is occupied.
        free_thresh:     Normalised pixel threshold below which a cell is free.
        start_poses:     List of ``[x, y, theta]`` valid spawn poses.
        track_width:     Nominal track width in metres.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError:        If ``resolution`` is not positive.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")

    origin = origin or [0.0, 0.0, 0.0]
    if len(origin) != 3:
        raise ValueError(f"origin must have 3 elements, got {origin}")

    # Copy PNG to the output directory
    out_dir = os.path.dirname(os.path.abspath(output_yaml))
    os.makedirs(out_dir, exist_ok=True)
    png_name = os.path.basename(input_path)
    dest_png = os.path.join(out_dir, png_name)

    if not os.path.abspath(input_path) == os.path.abspath(dest_png):
        img = iio.imread(input_path)
        iio.imwrite(dest_png, img)

    cfg: dict = {
        "image": png_name,
        "resolution": resolution,
        "origin": origin,
        "negate": negate,
        "occupied_thresh": occupied_thresh,
        "free_thresh": free_thresh,
    }
    if start_poses:
        cfg["start_poses"] = [list(map(float, p)) for p in start_poses]
    if track_width > 0:
        cfg["track_width"] = float(track_width)

    with open(output_yaml, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)

    print(f"Map written to: {output_yaml}")
    print(f"  image      : {dest_png}")
    print(f"  resolution : {resolution} m/pixel")


def create_oval_track(
    output_dir: str,
    name: str = "oval",
    image_size: int = 200,
    track_width_px: int = 20,
    resolution: float = 0.05,
) -> str:
    """Generate a simple oval track PNG + YAML for quick testing.

    Args:
        output_dir:     Directory to write the map files.
        name:           Base filename (without extension).
        image_size:     Edge length of the square image in pixels.
        track_width_px: Track corridor width in pixels.
        resolution:     Metres per pixel.

    Returns:
        Path to the written ``.yaml`` file.

    Raises:
        ValueError: If ``image_size`` < 10 or ``track_width_px`` < 1.
    """
    if image_size < 10:
        raise ValueError(f"image_size must be at least 10, got {image_size}")
    if track_width_px < 1:
        raise ValueError(f"track_width_px must be at least 1, got {track_width_px}")

    # Start with all black (occupied)
    img = np.zeros((image_size, image_size), dtype=np.uint8)

    cx, cy = image_size // 2, image_size // 2
    r_outer = int(image_size * 0.4)
    r_inner = r_outer - track_width_px

    rows, cols = np.ogrid[:image_size, :image_size]
    dist_sq = (rows - cy) ** 2 + (cols - cx) ** 2
    track_mask = (dist_sq <= r_outer**2) & (dist_sq >= r_inner**2)
    img[track_mask] = 255  # free space is white

    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{name}.png")
    iio.imwrite(png_path, img)

    # Compute start pose at the rightmost point of the outer ring
    start_x = float(cx + r_outer - track_width_px // 2) * resolution
    start_y = float(cy) * resolution
    start_poses = [[start_x, start_y, 0.0]]

    yaml_path = os.path.join(output_dir, f"{name}.yaml")
    png_to_ros_yaml(
        input_path=png_path,
        output_yaml=yaml_path,
        resolution=resolution,
        origin=[0.0, 0.0, 0.0],
        start_poses=start_poses,
        track_width=float(track_width_px) * resolution,
    )
    return yaml_path


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Convert a PNG track image to a ROS occupancy-grid YAML map.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input PNG file path.")
    parser.add_argument("--output", required=True, help="Output YAML file path.")
    parser.add_argument("--resolution", type=float, default=0.05, help="Metres per pixel.")
    parser.add_argument(
        "--origin",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "THETA"),
        help="World-frame origin of the bottom-left pixel.",
    )
    parser.add_argument(
        "--negate", type=int, default=0, choices=[0, 1], help="0=white-is-free, 1=black-is-free."
    )
    parser.add_argument(
        "--track-width", type=float, default=0.0, help="Nominal track width in metres."
    )
    return parser


if __name__ == "__main__":  # pragma: no cover
    _args = _build_arg_parser().parse_args()
    png_to_ros_yaml(
        input_path=_args.input,
        output_yaml=_args.output,
        resolution=_args.resolution,
        origin=_args.origin,
        negate=_args.negate,
        track_width=_args.track_width,
    )
