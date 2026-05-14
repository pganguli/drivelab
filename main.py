"""drivelab MVP demonstration.

Loads a vehicle2 (BMW 320i / CommonRoad) environment from the Austin circuit
map (PNG+YAML), runs a short episode with a disparity-extender reactive
planner, and prints per-step telemetry plus an episode summary.

Run with:
    .venv/bin/python main.py
"""

import gymnasium as gym
import numpy as np
from numba import njit

from drivelab import make_env

MAP_PATH: str = "maps/Austin/Austin_map.yaml"
MAX_STEPS: int = 500
SEED: int = 42

# LiDAR constants — must match LidarSensor(fov=...)
_LIDAR_FOV: float = 4.7  # rad ≈ 270°
_LIDAR_MIN_ANGLE: float = -_LIDAR_FOV / 2.0
# BMW 320i (CommonRoad vehicle2) constants
_BMW_MAX_STEER_VEL: float = 0.4  # rad/s; CommonRoad p.steering.v_max
_BMW_WIDTH: float = 1.674  # m; CommonRoad p.w

# Disparity-extender planner tuning constants
_FORWARD_CONE_HALF_ANGLE: float = 60.0 * np.pi / 180.0  # rad; wall-check cone half-angle
_ACCEL_FLOOR_MPS2: float = 1.5  # m/s²; minimum acceleration so the car can always steer


# ---------------------------------------------------------------------------
# JIT kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _extend_disparities(
    values: np.ndarray,
    disparities: np.ndarray,
    car_width: float,
    samples_per_radian: float,
) -> np.ndarray:
    masked = np.copy(values)
    for d in disparities:
        a = values[d]
        b = values[d + 1]
        if b < a:
            nearer_value = b
            nearer_index = d + 1
            extend_positive = False
        else:
            nearer_value = a
            nearer_index = d
            extend_positive = True
        radians_per_sample = 1.0 / samples_per_radian
        dist_between_samples = nearer_value * radians_per_sample
        samples_to_extend = int(np.ceil(car_width / dist_between_samples))
        current_index = nearer_index
        for _ in range(samples_to_extend):
            if current_index < 0:
                break
            if current_index >= len(masked):
                break
            if masked[current_index] > nearer_value:
                masked[current_index] = nearer_value
            if extend_positive:
                current_index += 1
            else:
                current_index -= 1
    return masked


@njit(cache=True)
def _find_best_angle(
    limited_values: np.ndarray,
    min_considered_angle: float,
    samples_per_radian: float,
) -> tuple[float, float]:
    best_distance = -1.0e10
    best_angle = 0.0
    for i in range(len(limited_values)):
        distance = limited_values[i]
        if distance > best_distance:
            best_angle = min_considered_angle + float(i) / samples_per_radian
            best_distance = distance
    return best_distance, best_angle


# ---------------------------------------------------------------------------
# Disparity extender planner
# ---------------------------------------------------------------------------


class DisparityExtenderPlanner:
    """Reactive obstacle-avoidance planner using disparity extension.

    1. Finds sudden jumps (disparities) between adjacent LiDAR beams.
    2. Blooms the nearer side of each disparity by the car width to mask corners.
    3. Steers toward the furthest point in the masked forward scan.
    Speed is scaled with forward clearance; zero at min_distance, max at
    no_obstacles_distance.  The computed speed is passed as the acceleration
    command (ax in m/s²) since both are monotone in forward clearance.

    Args:
        car_width:             Physical car width in metres (default BMW 320i + 0.1 m margin).
        disparity_threshold:   Minimum range jump (m) to count as a disparity (default 0.3 m).
        min_speed:             Minimum commanded speed when obstacles are present (default 3 m/s).
        max_speed:             Maximum commanded speed at mid-range clearance (default 6 m/s).
        absolute_max_speed:    Speed command when the track is fully clear (default 8 m/s).
        min_distance:          Clearance below which accel is zeroed (default 0.5 m).
        no_obstacles_distance: Clearance above which max speed is applied (default 6 m).
        search_half_angle:     Half-angle of the forward search window in radians (default ±110°).
    """

    def __init__(
        self,
        car_width: float = _BMW_WIDTH + 0.1,
        disparity_threshold: float = 0.3,
        min_speed: float = 3.0,
        max_speed: float = 6.0,
        absolute_max_speed: float = 8.0,
        min_distance: float = 0.5,
        no_obstacles_distance: float = 6.0,
        search_half_angle: float = 110.0 * np.pi / 180.0,
    ) -> None:
        self.car_width = car_width
        self.disparity_threshold = disparity_threshold
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.absolute_max_speed = absolute_max_speed
        self.min_distance = min_distance
        self.no_obstacles_distance = no_obstacles_distance
        # ±search_half_angle (default ±110°) so that at hairpins, exit beams
        # survive past the bloomed region and remain inside the search window.
        self.min_considered_angle = -search_half_angle
        self.max_considered_angle = search_half_angle

    def _get_index(self, angle: float, num_beams: int) -> int:
        return int(((angle - _LIDAR_MIN_ANGLE) / _LIDAR_FOV) * (num_beams - 1))

    def plan(self, obs: dict) -> np.ndarray:
        """Return ``[steer_velocity (rad/s), accel (m/s²)]`` from a drivelab observation."""
        lidar_distances = obs["lidar"].astype(np.float64)
        num_beams = len(lidar_distances)
        samples_per_radian = num_beams / _LIDAR_FOV

        # 1. Extend disparities to mask corners
        disparities = np.where(np.abs(np.diff(lidar_distances)) >= self.disparity_threshold)[
            0
        ].astype(np.int32)
        masked = _extend_disparities(
            lidar_distances, disparities, self.car_width, samples_per_radian
        )

        # 2. Find best steering angle in forward hemisphere
        min_idx = self._get_index(self.min_considered_angle, num_beams)
        max_idx = self._get_index(self.max_considered_angle, num_beams)
        forward_dist, target_angle = _find_best_angle(
            masked[min_idx:max_idx], self.min_considered_angle, samples_per_radian
        )

        # 3. Speed → acceleration command
        # Use the more constraining of: target-angle clearance vs. forward wall.
        # Without the forward-wall check, the car sees a large target distance
        # (the turn opening) and keeps full speed even when a hairpin wall is
        # straight ahead.  ±_FORWARD_CONE_HALF_ANGLE catches the end wall early
        # enough to brake before the car arrives at the hairpin.
        fwd_half = int(_FORWARD_CONE_HALF_ANGLE * samples_per_radian)
        mid = num_beams // 2
        fwd_wall_dist = float(np.min(lidar_distances[mid - fwd_half : mid + fwd_half + 1]))
        speed_dist = min(forward_dist, fwd_wall_dist)

        if speed_dist <= self.min_distance:
            accel = 0.0
        elif speed_dist >= self.no_obstacles_distance:
            accel = self.absolute_max_speed
        else:
            dist_range = self.no_obstacles_distance - self.min_distance
            accel = self.min_speed + (self.max_speed - self.min_speed) * (
                (speed_dist - self.min_distance) / dist_range
            )

        steer = float(np.clip(target_angle, -_BMW_MAX_STEER_VEL, _BMW_MAX_STEER_VEL))

        # 4. Reduce speed proportionally to turn sharpness, but floor at
        # _ACCEL_FLOOR_MPS2 so the model always has enough speed to generate
        # lateral tyre force.
        turn_fraction = abs(steer) / _BMW_MAX_STEER_VEL
        accel = max(accel * (1.0 - 0.8 * turn_fraction), _ACCEL_FLOOR_MPS2)

        return np.array([steer, accel], dtype=np.float64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 60)
    print("drivelab MVP demo")
    print("=" * 60)

    # --- Build environment ------------------------------------------------
    print(f"\nLoading map : {MAP_PATH}")
    env = make_env("vehicle2", map_path=MAP_PATH, render_mode="online")

    w_map = env.world_map
    h, w = w_map.occupancy.shape
    print(f"  resolution : {w_map.resolution:.5f} m/px")
    print(
        f"  grid size  : {w} x {h} px  ({w * w_map.resolution:.1f} x {h * w_map.resolution:.1f} m)"
    )
    print(f"  EDT max    : {w_map.edt.max():.2f} m")

    action_keys = ["steer_velocity (rad/s)", "accel (m/s²)"]
    action_space = env.action_space
    assert isinstance(action_space, gym.spaces.Box)
    print(f"\nAction space : [{', '.join(action_keys)}]")
    print(f"  low  = {action_space.low}")
    print(f"  high = {action_space.high}")
    obs_keys = [type(env.observation_space).__name__]
    print(f"Obs keys     : {obs_keys}")

    # --- Reset ------------------------------------------------------------
    print(f"\n{'─' * 60}")
    print(f"Reset (seed={SEED})")
    obs, info = env.reset(seed=SEED)

    lidar_min = float(obs["lidar"].min())
    imu_ax = float(obs["imu"][0])
    print(f"  clearance  : {info['clearance']:.3f} m")
    print(f"  lidar min  : {lidar_min:.3f} m")
    print(f"  IMU accel x: {imu_ax:.4f} m/s²")

    # --- Episode loop -----------------------------------------------------
    print(f"\n{'─' * 60}")
    print(
        f"{'Step':>5}  {'steer':>7}  {'accel':>6}  "
        f"{'reward':>8}  {'Σreward':>9}  "
        f"{'clearance':>9}  {'lidar_min':>9}  {'speed':>7}"
    )
    print("─" * 60)

    planner = DisparityExtenderPlanner()
    total_reward = 0.0
    terminated = truncated = False
    step = 0

    while True:
        action = planner.plan(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        state = env._state  # no public state property; direct access for demo telemetry only
        if state is None:
            speed = 0.0
        else:
            speed = float(np.sqrt(state.vx**2 + state.vy**2))
        lidar_min = float(obs["lidar"].min())

        if step % 50 == 0 or terminated or truncated:
            print(
                f"{step:5d}  "
                f"{action[0]:+7.3f}  "
                f"{action[1]:6.1f}  "
                f"{reward:+8.4f}  "
                f"{total_reward:+9.4f}  "
                f"{info['clearance']:9.3f}  "
                f"{lidar_min:9.3f}  "
                f"{speed:7.3f}"
            )

        if terminated or truncated:
            break

        step += 1

    # --- Summary ----------------------------------------------------------
    print(f"\n{'─' * 60}")
    if terminated:
        reason = "collision"
    elif truncated:
        reason = "max_steps"
    else:
        reason = "running"
    print(f"Episode ended : {reason}")
    print(f"Steps run     : {step + 1}")
    print(f"Total reward  : {total_reward:.4f}")

    env.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
