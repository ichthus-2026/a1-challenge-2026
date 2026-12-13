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
    """Paper-faithful base reward plus multicar passing/collision terms."""

    # GT Sophy reward weights
    W_CP = 1.0       # course progress (meters)
    W_SOC = 0.01     # off-course penalty
    W_W = 0.01       # wall contact penalty
    W_TS = 0.25      # tyre-slip penalty (paper value, Hz-independent)

    # Multicar reward weights
    W_PS = 3.0       # passing bonus (GT Sophy / paper 2504.09021 r^t)
    W_C = 6.0        # fixed car collision penalty
    W_V = 0.5        # velocity-based collision penalty (-delta_v^2, m/s basis)
    W_SC = 0.0       # steering change penalty
    W_SH = 0.0       # steering history / weave penalty
    STEER_HISTORY_SHARPNESS = 40.0
    STEER_HISTORY_OFFSET = 0.10
    STEER_HISTORY_DEADZONE = 0.04
    OFFTRACK_MODE = 'quad_kmh'  # 'quad_kmh' or 'linear_mps'
    WALL_MODE = 'quad_kmh'      # 'quad_kmh' or 'linear_mps'
    W_SOC_LINEAR = 1.0          # off-track penalty coefficient for speed_ms
    W_W_LINEAR = 2.0            # wall penalty coefficient for speed_ms
    LAP_COMPLETE_BONUS = 0.0
    FINISH_BONUS = 0.0
    # GT Sophy / paper 2504.09021 passing bonus window, on Δp = ego_s - opp_s.
    # Rear bound: opp can be up to |PS_WINDOW_REAR_M| m ahead of ego (Δp ≥ REAR).
    # Front bound: ego can be up to PS_WINDOW_FRONT_M m ahead of opp (Δp ≤ FRONT).
    # Paper defaults: b = -20 (rear), f = +40 (front). Max-OR over prev/curr.
    PS_WINDOW_REAR_M = -20.0
    PS_WINDOW_FRONT_M = 40.0
    # Fixed threshold used solely for overtake event logging.
    OVERTAKE_EVENT_THRESHOLD_M = 2.0
    # Per-step |gap| guard. Real overtakes are bounded by rel_speed * dt
    # (roughly single-digit metres at 10Hz). Anything larger means either:
    #   - lap-line wrap (Δgap ≈ track_length / 2)
    #   - chase respawn / scenario teleport
    #   - centerline aliasing while a car is stopped near a folded section
    # Those discontinuities should not fire passing reward or sign-flip counts.
    WRAP_GUARD_M = 30.0
    RESET_PENALTY = 12.0  # unrecoverable scenario reset penalty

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
        self._last_reward_info = {}
        self._dt = 1.0 / 10.0
        self._prev_gaps = {}  # opp_index → prev gap for R_ps
        self._episode_overtakes = 0
        self._episode_overtaken = 0
        self._episode_collisions = 0
        self._episode_min_gap_m = float('inf')
        self._last_applied_steer = 0.0
        self._last_steer_delta = 0.0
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
        self._last_reward_info = {}
        self._dt = dt
        self._prev_gaps = {}
        self._episode_overtakes = 0
        self._episode_overtaken = 0
        self._episode_collisions = 0
        self._episode_min_gap_m = float('inf')
        self._last_applied_steer = 0.0
        self._last_steer_delta = 0.0
        self._elapsed_time_s = 0.0
        self._lap_start_time_s = 0.0

    def set_dt(self, dt):
        self._dt = max(float(dt), 1e-6)

    def clear_multicar_history(self):
        """Forget pairwise gap history after opponent reset/teleport jumps."""
        self._prev_gaps = {}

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
        # Progress delta in meters (handles wrap-around)
        raw_delta = progress - self._last_progress

        self._step_count += 1
        self._elapsed_time_s += self._dt

        # Lap detection
        lap_completed = False
        if raw_delta < -0.5 and self._last_progress > 0.8 and progress < 0.2:
            # Wrap-around: crossed start/finish line
            progress_delta = (1.0 - self._last_progress) + progress
            # Only count lap if car drove at least 80% of track since last lap
            lap_progress_m = self._total_progress_m - self._lap_start_progress_m
            if lap_progress_m > self._track_length * 0.8:
                self._lap_count += 1
                lap_completed = True
                self._last_lap_time = self._elapsed_time_s - self._lap_start_time_s
                self._lap_start_step = self._step_count
                self._lap_start_time_s = self._elapsed_time_s
                self._lap_start_progress_m = self._total_progress_m
        elif raw_delta > 0.5 and self._last_progress < 0.2 and progress > 0.8:
            # Reverse wrap: going backward past start line
            progress_delta = -(self._last_progress + (1.0 - progress))
        else:
            progress_delta = raw_delta

        progress_m = progress_delta * self._track_length  # meters

        # R_cp: course progress (meters, can be negative)
        # Off-course masking: R_cp = 0 when off-course (prevent corner cutting)
        if is_off_course:
            r_cp = 0.0
        else:
            r_cp = self.W_CP * progress_m

        speed_ms = float(speed_kmh) / 3.6

        # R_soc: off-course penalty
        if is_off_course:
            if self.OFFTRACK_MODE == 'linear_mps':
                r_soc = -self.W_SOC_LINEAR * abs(speed_ms)
            else:
                r_soc = -self.W_SOC * self._dt * (speed_kmh ** 2)
        else:
            r_soc = 0.0

        # R_w: wall contact penalty
        if min_wall is None:
            min_wall = self._geo.get_wall_sdf(x, y, yaw_deg)

        if min_wall < self.WALL_CONTACT_DIST:
            if self.WALL_MODE == 'linear_mps':
                r_w = -self.W_W_LINEAR * abs(speed_ms)
            else:
                r_w = -self.W_W * self._dt * (speed_kmh ** 2)
        else:
            r_w = 0.0

        # R_ts: tyre-slip penalty (per-tyre if available, else body slip)
        if tyre_slip_angles is not None and tyre_slip_ratios is not None:
            # Paper formula: -Σ min(|slip_ratio_i|, 1.0) × |slip_angle_i|
            r_ts = 0.0
            for sa, sr in zip(tyre_slip_angles, tyre_slip_ratios):
                r_ts -= min(abs(sr), 1.0) * abs(sa)
            r_ts *= self.W_TS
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

        # Total reward
        reward = r_cp + r_soc + r_w + r_ts + r_sc + r_sh + r_lap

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
            'r_ts': float(r_ts),
            'r_ps': 0.0,
            'r_c': 0.0,
            'r_r': 0.0,
            'r_sc': float(r_sc),
            'r_sh': float(r_sh),
            'r_lap': float(r_lap),
            'r_finish': 0.0,
            'r_reset': 0.0,
            'r_dirty_pass': 0.0,
            'rank': 1,
            'closest_gap_m': float(self._track_length),
            'closest_ahead_gap_m': float(self._track_length),
            'closest_behind_gap_m': float(self._track_length),
            'overtake_step': 0,
            'overtaken_step': 0,
            'dirty_pass_step': 0,
            'dirty_pass_targets': [],
            'ep_overtakes': 0,
            'ep_overtaken': 0,
            'ep_min_gap_m': float(self._track_length),
            'progress_m': float(progress_m),
            'min_wall_dist': float(min_wall) if min_wall != float('inf') else 20.0,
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
                         opp_indices=None,
                         track_length=4221.4, collision_event=False,
                         collision_rel_speed_kmh=None):
        """Compute multicar reward: base 4 + symmetric passing/collision terms.

        `R_ps` is applied on signed relative gap changes so it rewards both:
        - closing on cars ahead (overtaking)
        - increasing gap to cars behind (defending)

        This is closer to the GT Sophy racing reward intent than a purely
        ahead-only gap-closing bonus.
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
        overtaken_step = 0
        overtake_target_idxs = []   # actual car_idx of opps ego just passed
        overtaken_target_idxs = []  # actual car_idx of opps that passed ego
        r_ps_by_target = {}
        if opp_s_ms and opp_active:
            for i, (os_m, active) in enumerate(zip(opp_s_ms, opp_active)):
                if not active or os_m is None:
                    self._prev_gaps.pop(i, None)
                    continue
                curr_gap = _wrap_to_half(os_m - ego_s_m, track_length)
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
                    # Lap wraparound guard. Real per-step gap change is bounded
                    # by rel_speed × dt (≤6m@10Hz, ≤18m@30Hz). Any larger jump
                    # is the _wrap_to_half flipping sign at the start/finish
                    # line — skip r_ps and overtake event for this step.
                    is_wrap = abs(curr_gap - prev_gap) > self.WRAP_GUARD_M
                    if not is_wrap:
                        # GT Sophy / paper 2504.09021 passing bonus:
                        #   r = W_PS * (Δp_curr - Δp_prev) where Δp = ego_s - opp_s
                        # curr_gap = opp_s - ego_s = -Δp, so r = W_PS * (prev - curr).
                        delta_p_prev = -prev_gap
                        delta_p_curr = -curr_gap
                        in_window = (
                            self.PS_WINDOW_REAR_M <= delta_p_prev <= self.PS_WINDOW_FRONT_M or
                            self.PS_WINDOW_REAR_M <= delta_p_curr <= self.PS_WINDOW_FRONT_M
                        )
                        if in_window:
                            contrib = self.W_PS * (prev_gap - curr_gap)
                            r_ps += contrib
                            if opp_indices is not None and i < len(opp_indices):
                                target_idx = int(opp_indices[i])
                                r_ps_by_target[target_idx] = (
                                    float(r_ps_by_target.get(target_idx, 0.0)) +
                                    float(contrib)
                                )
                        # Overtake event: pure sign flip. Threshold-based
                        # (e.g., curr<-2) misses real overtakes when per-step
                        # |Δgap| < 2m brackets land just inside ±2.
                        if prev_gap > 0.0 and curr_gap <= 0.0:
                            overtake_step += 1
                            if opp_indices is not None and i < len(opp_indices):
                                overtake_target_idxs.append(int(opp_indices[i]))
                        elif prev_gap < 0.0 and curr_gap >= 0.0:
                            overtaken_step += 1
                            if opp_indices is not None and i < len(opp_indices):
                                overtaken_target_idxs.append(int(opp_indices[i]))
                self._prev_gaps[i] = curr_gap

        if closest_gap_m < self._episode_min_gap_m:
            self._episode_min_gap_m = closest_gap_m
        self._episode_overtakes += overtake_step
        self._episode_overtaken += overtaken_step
        rank = ahead_count + 1

        r_c = -self.W_C if collision_event else 0.0
        if collision_event:
            self._episode_collisions += 1
        rel_speed_ms = max(float(collision_rel_speed_kmh or 0.0), 0.0) / 3.6
        r_r = -self.W_V * (rel_speed_ms ** 2) if rel_speed_ms > 0.0 else 0.0

        total = base_reward + r_ps + r_c + r_r
        if np.isnan(total):
            total = 0.0

        self._last_reward_info['r_ps'] = float(r_ps)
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
        self._last_reward_info['overtaken_step'] = int(overtaken_step)
        self._last_reward_info['overtake_targets'] = overtake_target_idxs
        self._last_reward_info['overtaken_targets'] = overtaken_target_idxs
        self._last_reward_info['r_ps_by_target'] = [
            {'target': int(target_idx), 'reward': float(val)}
            for target_idx, val in sorted(r_ps_by_target.items())
        ]
        self._last_reward_info['ep_overtakes'] = int(self._episode_overtakes)
        self._last_reward_info['ep_overtaken'] = int(self._episode_overtaken)
        self._last_reward_info['ep_collisions'] = int(self._episode_collisions)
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
