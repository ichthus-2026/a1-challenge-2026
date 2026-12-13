"""Paper-faithful reward: GT Sophy (Wurman et al., Nature 602, 2022).

R = R_cp + R_soc + R_w + R_ts

  R_cp:  course progress in meters (can be negative)       w=1.0
  R_soc: off-course penalty (-dt_off × v_kph²)             w=0.01
  R_w:   wall contact penalty (-dt_wall × v_kph²)          w=0.01
  R_ts:  tyre-slip penalty (-|slip_angle|)                  w=0.25

No lap bonus, no speed reward, no time penalty.
Off-course masking: R_cp = 0 when off-course (prevent corner cutting).
Termination: max_steps only + no_progress safety net.
"""

import math
import numpy as np


def _wrap_to_half(delta, length):
    """Wrap delta to [-length/2, length/2]."""
    half = length * 0.5
    while delta > half:
        delta -= length
    while delta < -half:
        delta += length
    return delta


class RewardComputer:
    """Paper-faithful 4-term reward (GT Sophy) + R_ps passing reward."""

    REWARD_PROFILE = 'paper_faithful'

    # GT Sophy reward weights
    W_CP = 1.0       # course progress (meters)
    W_SOC = 0.01     # off-course penalty
    W_W = 0.01       # wall contact penalty
    W_TS = 0.25      # tyre-slip penalty (paper value, Hz-independent)
    W_SPEED = 0.0    # optional speed bonus term (GT7-Sophy original)
    W_TYRE_SLIP_ANGLE = 0.0  # extra wheel slip-angle penalty, disabled by default
    W_REAR_SLIP_RATIO = 0.0  # extra rear longitudinal slip penalty, disabled by default
    TYRE_SLIP_ANGLE_DEADZONE_RAD = 0.03
    TYRE_SLIP_RATIO_DEADZONE = 0.05
    TYRE_SLIP_SPEED_FLOOR_MPS = 5.0

    # Multicar reward weights
    W_PS = 0.5       # passing reward (gap closing)
    W_C = 6.0        # fixed car collision penalty
    W_V = 0.5        # velocity-based collision penalty (-delta_v^2, m/s basis)
    W_PASS_SAFE = 0.25  # clean completed pass reward
    W_OVERTAKEN = 0.0
    CLEAN_PASS_MIN_LATERAL_M = 0.0
    CLEAN_PASS_COLLISION_COOLDOWN_STEPS = 0
    W_SC = 0.0       # steering change penalty
    W_SH = 0.0       # steering history / weave penalty
    STEER_HISTORY_SHARPNESS = 40.0
    STEER_HISTORY_OFFSET = 0.10
    STEER_HISTORY_DEADZONE = 0.04
    OFFTRACK_MODE = 'quad_kmh'  # 'quad_kmh' or 'linear_mps'
    WALL_MODE = 'quad_kmh'      # 'quad_kmh' or 'linear_mps'
    PROGRESS_CAP_M = None
    PROGRESS_OFFTRACK_MASK = True
    USE_ACCUMULATED_OFFCOURSE_TIME = False
    USE_ACCUMULATED_WALL_TIME = False
    WALL_CONTACT_GUARD_M = 0.0
    WALL_SPEED_FLOOR_MPS = 0.0
    MAX_SPEED_MPS = 30.0
    W_SOC_LINEAR = 1.0          # off-track penalty coefficient for speed_ms
    W_W_LINEAR = 2.0            # wall penalty coefficient for speed_ms
    W_CORNER_OVERSPEED = 0.0
    CORNER_OVERSPEED_LOOKAHEAD_M = (10.0, 20.0, 35.0)
    CORNER_OVERSPEED_MIN_CURVATURE = 0.005
    CORNER_TARGET_BASE_MPS = 30.0
    CORNER_TARGET_CURVATURE_GAIN = 450.0
    CORNER_TARGET_MIN_MPS = 8.0
    CORNER_TARGET_MAX_MPS = 30.0
    W_NEAR_WALL_SPEED = 0.0
    NEAR_WALL_THRESHOLD_M = 2.0
    NEAR_WALL_SPEED_FLOOR_MPS = 12.0
    LAP_COMPLETE_BONUS = 0.0
    FINISH_BONUS = 0.0
    PS_DEADBAND = 2.0  # meters — ignore tiny gap oscillations
    PASS_CROSSING_WINDOW_M = 30.0
    RESET_PENALTY = 12.0  # unrecoverable episode penalty

    # Wall contact detection threshold (meters)
    # Walls in sangam_track_mgeo.json are corrected +0.4m outward to match
    # actual wall positions (measured from 248 markers).
    # SDF < 0.5 means car body is within ~0.5m of the actual wall.
    WALL_CONTACT_DIST = 0.5


    def __init__(self, track_geometry):
        self._geo = track_geometry
        self._track_length = track_geometry.total_length

        # Episode state
        self._last_progress = 0.0
        self._total_progress_m = 0.0
        self._lap_count = 0
        self._lap_start_step = 0
        self._step_count = 0
        self._last_lap_time = 0.0
        self._lap_start_progress_m = 0.0
        self._lap_timer_started = False
        self._last_reward_info = {}
        self._dt = 1.0 / 10.0
        self._prev_gaps = {}  # opp_index → prev gap for R_ps
        self._opp_side_states = {}  # opp_index -> stable side (+ahead / -behind)
        self._episode_overtakes = 0
        self._episode_overtaken = 0
        self._episode_collisions = 0
        self._episode_min_gap_m = float('inf')
        self._last_applied_steer = 0.0
        self._last_steer_delta = 0.0
        self._wall_time = 0.0
        self._offcourse_time = 0.0
        self._phys_dist_m = 0.0
        self._last_xy = None
        self._elapsed_time_s = 0.0
        self._lap_start_time_s = 0.0

    def reset(self, spawn_progress=0.0, dt=1.0 / 10.0):
        """Reset for new episode."""
        self._last_progress = spawn_progress
        self._total_progress_m = 0.0
        self._lap_count = 0
        self._lap_start_step = 0
        self._step_count = 0
        self._last_lap_time = 0.0
        self._lap_start_progress_m = 0.0
        self._lap_timer_started = False
        self._last_reward_info = {}
        self._dt = dt
        self._prev_gaps = {}
        self._opp_side_states = {}
        self._episode_overtakes = 0
        self._episode_overtaken = 0
        self._episode_collisions = 0
        self._episode_min_gap_m = float('inf')
        self._last_applied_steer = 0.0
        self._last_steer_delta = 0.0
        self._wall_time = 0.0
        self._offcourse_time = 0.0
        self._phys_dist_m = 0.0
        self._last_xy = None
        self._elapsed_time_s = 0.0
        self._lap_start_time_s = 0.0

    def compute(self, x, y, speed_kmh, progress,
                is_off_course=False, slip_angle=0.0,
                steer=0.0, yaw_deg=0.0, min_wall=None,
                tyre_slip_angles=None, tyre_slip_ratios=None):
        """Compute paper-faithful 4-term reward.

        Args:
            x, y: MORAI MGeo position
            speed_kmh: vehicle speed in km/h
            progress: track progress [0, 1]
            is_off_course: whether vehicle is outside drivable area
            slip_angle: vehicle body slip angle in radians
            steer: steering command (unused, kept for interface compat)
            yaw_deg: vehicle heading (unused, kept for interface compat)
            min_wall: pre-computed swept SDF min (from env.py). If None, computed here.

        Returns:
            (reward, info_dict)
        """
        # Track physical distance traveled since episode reset.
        if self._last_xy is None:
            step_dist_m = 0.0
        else:
            step_dist_m = math.hypot(float(x) - self._last_xy[0], float(y) - self._last_xy[1])
        self._phys_dist_m += step_dist_m
        self._last_xy = (float(x), float(y))

        # Progress delta in meters (handles wrap-around)
        raw_delta = progress - self._last_progress

        self._step_count += 1
        self._elapsed_time_s += self._dt

        # Lap detection
        lap_completed = False
        if raw_delta < -0.5 and self._last_progress > 0.8 and progress < 0.2:
            # Wrap-around: crossed start/finish line
            progress_delta = (1.0 - self._last_progress) + progress
            progress_m_at_wrap = max(0.0, progress_delta * self._track_length)
            lap_progress_m = (
                self._total_progress_m + progress_m_at_wrap -
                self._lap_start_progress_m
            )
            if not self._lap_timer_started:
                # First finish-line crossing only arms the lap timer. A valid
                # lap time requires a complete finish-line-to-finish-line lap.
                self._lap_timer_started = True
                self._lap_start_step = self._step_count
                self._lap_start_progress_m = self._total_progress_m + progress_m_at_wrap
                self._lap_start_time_s = self._elapsed_time_s
            elif lap_progress_m >= self._track_length:
                self._lap_count += 1
                lap_completed = True
                self._last_lap_time = self._elapsed_time_s - self._lap_start_time_s
                self._lap_start_step = self._step_count
                self._lap_start_progress_m = self._total_progress_m + progress_m_at_wrap
                self._lap_start_time_s = self._elapsed_time_s
        elif raw_delta > 0.5 and self._last_progress < 0.2 and progress > 0.8:
            # Reverse wrap: going backward past start line
            progress_delta = -(self._last_progress + (1.0 - progress))
        else:
            progress_delta = raw_delta

        progress_m = progress_delta * self._track_length  # meters
        if self.PROGRESS_CAP_M is not None:
            progress_m = max(-float(self.PROGRESS_CAP_M), min(float(self.PROGRESS_CAP_M), progress_m))

        # R_cp: course progress (meters, can be negative)
        # Off-course masking: R_cp = 0 when off-course (prevent corner cutting)
        if is_off_course and self.PROGRESS_OFFTRACK_MASK:
            r_cp = 0.0
        else:
            r_cp = self.W_CP * progress_m

        speed_ms = float(speed_kmh) / 3.6

        # R_soc: off-course penalty
        if is_off_course:
            if self.USE_ACCUMULATED_OFFCOURSE_TIME:
                prev_oc = self._offcourse_time
                self._offcourse_time += self._dt
                r_soc = -self.W_SOC * (self._offcourse_time - prev_oc) * (speed_ms ** 2)
            elif self.OFFTRACK_MODE == 'linear_mps':
                r_soc = -self.W_SOC_LINEAR * abs(speed_ms)
            else:
                r_soc = -self.W_SOC * self._dt * (speed_kmh ** 2)
        else:
            r_soc = 0.0

        # R_w: wall contact penalty
        if min_wall is None:
            min_wall = self._geo.get_wall_sdf(x, y, yaw_deg)

        wall_contact_active = (
            min_wall < self.WALL_CONTACT_DIST and
            self._phys_dist_m >= self.WALL_CONTACT_GUARD_M
        )
        if wall_contact_active:
            if self.USE_ACCUMULATED_WALL_TIME:
                prev_wall = self._wall_time
                self._wall_time += self._dt
                r_w = -self.W_W * (self._wall_time - prev_wall) * (
                    abs(speed_ms) + self.WALL_SPEED_FLOOR_MPS
                )
            elif self.WALL_MODE == 'linear_mps':
                r_w = -self.W_W_LINEAR * abs(speed_ms)
            else:
                r_w = -self.W_W * self._dt * (speed_kmh ** 2)
        else:
            r_w = 0.0

        r_corner = 0.0
        corner_max_curvature = 0.0
        corner_target_speed_mps = self.CORNER_TARGET_MAX_MPS
        if self.W_CORNER_OVERSPEED > 0.0:
            try:
                curvatures = self._geo.get_curvature_lookahead(
                    x, y, distances_m=self.CORNER_OVERSPEED_LOOKAHEAD_M)
                corner_max_curvature = max(abs(float(k)) for k, _ in curvatures)
            except Exception:
                corner_max_curvature = 0.0
            if corner_max_curvature >= self.CORNER_OVERSPEED_MIN_CURVATURE:
                corner_target_speed_mps = max(
                    float(self.CORNER_TARGET_MIN_MPS),
                    min(
                        float(self.CORNER_TARGET_MAX_MPS),
                        float(self.CORNER_TARGET_BASE_MPS)
                        - float(self.CORNER_TARGET_CURVATURE_GAIN)
                        * corner_max_curvature,
                    ),
                )
                excess_speed = max(0.0, speed_ms - corner_target_speed_mps)
                r_corner = -self.W_CORNER_OVERSPEED * (excess_speed ** 2)

        r_near_wall = 0.0
        if self.W_NEAR_WALL_SPEED > 0.0:
            wall_margin = float(min_wall)
            if wall_margin < self.NEAR_WALL_THRESHOLD_M:
                proximity = (
                    (self.NEAR_WALL_THRESHOLD_M - wall_margin)
                    / max(float(self.NEAR_WALL_THRESHOLD_M), 1e-6)
                )
                excess_speed = max(0.0, speed_ms - self.NEAR_WALL_SPEED_FLOOR_MPS)
                r_near_wall = (
                    -self.W_NEAR_WALL_SPEED * proximity * (excess_speed ** 2)
                )

        # R_ts: tyre-slip penalty (per-tyre if available, else body slip)
        r_tsa = 0.0
        r_rsr = 0.0
        tyre_slip_angle_mean_abs = 0.0
        rear_slip_ratio_max = 0.0
        if tyre_slip_angles is not None and tyre_slip_ratios is not None:
            # Paper formula: -Σ min(|slip_ratio_i|, 1.0) × |slip_angle_i|
            slip_angles = [float(sa) for sa in tyre_slip_angles]
            slip_ratios = [float(sr) for sr in tyre_slip_ratios]
            r_ts = 0.0
            for sa, sr in zip(slip_angles, slip_ratios):
                r_ts -= min(abs(sr), 1.0) * abs(sa)
            r_ts *= self.W_TS

            tyre_slip_angle_mean_abs = (
                float(sum(abs(sa) for sa in slip_angles) / len(slip_angles))
                if slip_angles else 0.0
            )
            if len(slip_ratios) >= 4:
                rear_slip_ratio_max = max(abs(slip_ratios[2]), abs(slip_ratios[3]))
            elif slip_ratios:
                rear_slip_ratio_max = max(abs(sr) for sr in slip_ratios)

            if speed_ms >= self.TYRE_SLIP_SPEED_FLOOR_MPS:
                if self.W_TYRE_SLIP_ANGLE > 0.0 and slip_angles:
                    deadzone = max(0.0, float(self.TYRE_SLIP_ANGLE_DEADZONE_RAD))
                    excess = [max(0.0, abs(sa) - deadzone) for sa in slip_angles]
                    mean_sq = sum(v * v for v in excess) / len(excess)
                    r_tsa = -self.W_TYRE_SLIP_ANGLE * mean_sq
                if self.W_REAR_SLIP_RATIO > 0.0 and slip_ratios:
                    deadzone = max(0.0, float(self.TYRE_SLIP_RATIO_DEADZONE))
                    excess_ratio = max(0.0, rear_slip_ratio_max - deadzone)
                    r_rsr = -self.W_REAR_SLIP_RATIO * (excess_ratio ** 2)
        else:
            r_ts = -self.W_TS * abs(slip_angle)

        steer_now = float(steer)
        steer_delta = steer_now - self._last_applied_steer
        r_sc = -self.W_SC * abs(steer_delta)
        sign_flip = (
            abs(steer_delta) > self.STEER_HISTORY_DEADZONE and
            abs(self._last_steer_delta) > self.STEER_HISTORY_DEADZONE and
            (steer_delta * self._last_steer_delta) < 0.0
        )
        if sign_flip:
            delta_sum = abs(steer_delta) + abs(self._last_steer_delta)
            r_sh = -self.W_SH * (
                1.0 + math.exp(
                    -self.STEER_HISTORY_SHARPNESS *
                    (delta_sum - self.STEER_HISTORY_OFFSET)
                )
            )
        else:
            r_sh = 0.0

        r_lap = self.LAP_COMPLETE_BONUS if lap_completed else 0.0
        r_speed = self.W_SPEED * (
            speed_ms / max(float(self.MAX_SPEED_MPS), 1e-6)
        )

        # Total reward
        reward = (
            r_cp + r_soc + r_w + r_corner + r_near_wall +
            r_ts + r_tsa + r_rsr + r_sc + r_sh + r_lap + r_speed
        )

        # Update state
        self._last_progress = progress
        self._total_progress_m += max(0.0, progress_m)
        self._last_steer_delta = steer_delta
        self._last_applied_steer = steer_now

        if np.isnan(reward):
            reward = 0.0

        self._last_reward_info = {
            'r_cp': float(r_cp),
            'r_soc': float(r_soc),
            'r_w': float(r_w),
            'r_corner': float(r_corner),
            'r_near_wall': float(r_near_wall),
            'r_ts': float(r_ts),
            'r_tsa': float(r_tsa),
            'r_rsr': float(r_rsr),
            'r_ps': 0.0,
            'r_c': 0.0,
            'r_r': 0.0,
            'r_sc': float(r_sc),
            'r_sh': float(r_sh),
            'r_lap': float(r_lap),
            'r_speed': float(r_speed),
            'r_finish': 0.0,
            'r_reset': 0.0,
            'rank': 1,
            'closest_gap_m': float(self._track_length),
            'closest_ahead_gap_m': float(self._track_length),
            'closest_behind_gap_m': float(self._track_length),
            'overtake_step': 0,
            'overtaken_step': 0,
            'ep_overtakes': 0,
            'ep_overtaken': 0,
            'ep_collisions': 0,
            'collision_event': 0,
            'ep_min_gap_m': float(self._track_length),
            'progress_m': float(progress_m),
            'min_wall_dist': float(min_wall) if min_wall != float('inf') else 20.0,
            'corner_max_curvature': float(corner_max_curvature),
            'corner_target_speed_mps': float(corner_target_speed_mps),
            'tyre_slip_angle_mean_abs': float(tyre_slip_angle_mean_abs),
            'rear_slip_ratio_max': float(rear_slip_ratio_max),
            'is_off_course': is_off_course,
            'lap_count': self._lap_count,
            'last_lap_time': self._last_lap_time,
        }

        return reward, self._last_reward_info

    def compute_multicar(self, x, y, speed_kmh, progress,
                         is_off_course=False, slip_angle=0.0,
                         steer=0.0, yaw_deg=0.0, min_wall=None,
                         tyre_slip_angles=None, tyre_slip_ratios=None,
                         ego_s_m=0.0, opp_s_ms=None, opp_active=None,
                         track_length=4221.4, collision_event=False,
                         collision_rel_speed_kmh=None,
                         collision_recent_steps=0,
                         ego_lateral_m=None, opp_lateral_ms=None,
                         enable_social_reward=True):
        """Compute 5-term reward: base 4 + R_ps (passing).

        R_ps rewards closing the gap to opponents (overtaking).
        """
        base_reward, base_info = self.compute(
            x, y, speed_kmh, progress,
            is_off_course=is_off_course, slip_angle=slip_angle,
            steer=steer, yaw_deg=yaw_deg, min_wall=min_wall,
            tyre_slip_angles=tyre_slip_angles,
            tyre_slip_ratios=tyre_slip_ratios)

        r_ps = 0.0
        ahead_count = 0
        closest_gap_m = float('inf')
        closest_ahead_gap_m = float('inf')
        closest_behind_gap_m = float('inf')
        overtake_step = 0
        raw_overtake_step = 0
        dirty_overtake_step = 0
        overtaken_step = 0
        clean_pass_lateral_m = float('inf')
        overtake_opponents = []
        overtaken_by_opponents = []
        blocked_by_collision = bool(collision_event) or int(collision_recent_steps or 0) > 0
        blocked_by_offcourse = bool(is_off_course)
        if opp_s_ms and opp_active:
            for i, (os_m, active) in enumerate(zip(opp_s_ms, opp_active)):
                if not active or os_m is None:
                    self._prev_gaps.pop(i, None)
                    self._opp_side_states.pop(i, None)
                    continue
                curr_gap = _wrap_to_half(os_m - ego_s_m, track_length)
                if curr_gap > self.PS_DEADBAND:
                    curr_side = 1
                elif curr_gap < -self.PS_DEADBAND:
                    curr_side = -1
                else:
                    curr_side = 0
                gap_abs = abs(curr_gap)
                if gap_abs < closest_gap_m:
                    closest_gap_m = gap_abs
                if curr_gap > 0.0:
                    ahead_count += 1
                    if curr_gap < closest_ahead_gap_m:
                        closest_ahead_gap_m = curr_gap
                else:
                    if gap_abs < closest_behind_gap_m:
                        closest_behind_gap_m = gap_abs
                if i in self._prev_gaps:
                    prev_gap = self._prev_gaps[i]
                    # Only reward closing gap to cars AHEAD (gap > 0)
                    # gap > 0 = opponent ahead, gap < 0 = opponent behind
                    if (enable_social_reward and
                            not blocked_by_collision and
                            not blocked_by_offcourse and
                            prev_gap > self.PS_DEADBAND and
                            curr_gap > self.PS_DEADBAND):
                        r_ps += self.W_PS * (prev_gap - curr_gap)
                    prev_side = self._opp_side_states.get(i)
                    crossing_nearby = (
                        min(abs(float(prev_gap)), abs(float(curr_gap)))
                        <= float(self.PASS_CROSSING_WINDOW_M)
                    )
                    if prev_side is not None and curr_side != 0 and curr_side != prev_side:
                        if crossing_nearby and prev_side > 0 and curr_side < 0:
                            raw_overtake_step += 1
                            overtake_opponents.append(i)
                            lateral_clearance = float('inf')
                            if ego_lateral_m is not None and opp_lateral_ms is not None:
                                try:
                                    lateral_clearance = abs(
                                        float(ego_lateral_m) - float(opp_lateral_ms[i])
                                    )
                                except (TypeError, ValueError, IndexError):
                                    lateral_clearance = float('inf')
                            if lateral_clearance < clean_pass_lateral_m:
                                clean_pass_lateral_m = lateral_clearance
                            clean_by_lateral = (
                                lateral_clearance >= float(self.CLEAN_PASS_MIN_LATERAL_M)
                            )
                            if (clean_by_lateral and
                                    not blocked_by_collision and
                                    not blocked_by_offcourse):
                                overtake_step += 1
                            else:
                                dirty_overtake_step += 1
                        elif crossing_nearby and prev_side < 0 and curr_side > 0:
                            overtaken_step += 1
                            overtaken_by_opponents.append(i)
                    if curr_side != 0:
                        self._opp_side_states[i] = curr_side
                elif curr_side != 0:
                    self._opp_side_states[i] = curr_side
                self._prev_gaps[i] = curr_gap

        if closest_gap_m < self._episode_min_gap_m:
            self._episode_min_gap_m = closest_gap_m
        self._episode_overtakes += overtake_step
        self._episode_overtaken += overtaken_step
        if collision_event:
            self._episode_collisions += 1
        rank = ahead_count + 1

        r_pass_safe = (
            self.W_PASS_SAFE * float(overtake_step)
            if (overtake_step > 0 and not collision_event and not is_off_course)
            else 0.0
        )
        r_overtaken = -self.W_OVERTAKEN * float(overtaken_step)
        r_c = -self.W_C if collision_event else 0.0
        rel_speed_ms = max(float(collision_rel_speed_kmh or 0.0), 0.0) / 3.6
        r_r = -self.W_V * (rel_speed_ms ** 2) if rel_speed_ms > 0.0 else 0.0

        total = base_reward + r_ps + r_pass_safe + r_overtaken + r_c + r_r
        if np.isnan(total):
            total = 0.0

        self._last_reward_info['r_ps'] = float(r_ps)
        self._last_reward_info['r_pass_safe'] = float(r_pass_safe)
        self._last_reward_info['r_overtaken'] = float(r_overtaken)
        self._last_reward_info['r_c'] = float(r_c)
        self._last_reward_info['r_r'] = float(r_r)
        self._last_reward_info.setdefault('r_sc', 0.0)
        self._last_reward_info.setdefault('r_sh', 0.0)
        self._last_reward_info['r_reset'] = 0.0
        if not math.isfinite(closest_gap_m):
            closest_gap_m = track_length
        if not math.isfinite(closest_ahead_gap_m):
            closest_ahead_gap_m = track_length
        if not math.isfinite(closest_behind_gap_m):
            closest_behind_gap_m = track_length
        ep_min_gap_m = self._episode_min_gap_m
        if not math.isfinite(ep_min_gap_m):
            ep_min_gap_m = track_length

        self._last_reward_info['rank'] = int(rank)
        self._last_reward_info['closest_gap_m'] = float(closest_gap_m)
        self._last_reward_info['closest_ahead_gap_m'] = float(closest_ahead_gap_m)
        self._last_reward_info['closest_behind_gap_m'] = float(closest_behind_gap_m)
        self._last_reward_info['overtake_step'] = int(overtake_step)
        self._last_reward_info['overtake_raw_step'] = int(raw_overtake_step)
        self._last_reward_info['overtake_dirty_step'] = int(dirty_overtake_step)
        self._last_reward_info['overtaken_step'] = int(overtaken_step)
        self._last_reward_info['overtake_opponents'] = list(overtake_opponents)
        self._last_reward_info['overtaken_by_opponents'] = list(overtaken_by_opponents)
        self._last_reward_info['ep_overtakes'] = int(self._episode_overtakes)
        self._last_reward_info['ep_overtaken'] = int(self._episode_overtaken)
        self._last_reward_info['ep_collisions'] = int(self._episode_collisions)
        self._last_reward_info['collision_event'] = int(bool(collision_event))
        self._last_reward_info['collision_recent_steps'] = int(collision_recent_steps or 0)
        self._last_reward_info['clean_pass_blocked_collision'] = int(blocked_by_collision)
        self._last_reward_info['clean_pass_blocked_offcourse'] = int(blocked_by_offcourse)
        self._last_reward_info['clean_pass_lateral_m'] = (
            float(clean_pass_lateral_m)
            if math.isfinite(clean_pass_lateral_m)
            else float(track_length)
        )
        self._last_reward_info['ep_min_gap_m'] = float(ep_min_gap_m)
        return total, self._last_reward_info

    @property
    def total_progress(self):
        return self._total_progress_m / self._track_length

    @property
    def total_progress_m(self):
        return self._total_progress_m

    @property
    def lap_count(self):
        return self._lap_count

    @property
    def last_lap_time(self):
        return self._last_lap_time

    @property
    def last_reward_info(self):
        return self._last_reward_info
