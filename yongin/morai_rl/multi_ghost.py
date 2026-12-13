"""Multi-Ghost 1vN obstacle scheduler — 14 slots sharing per-instance lap state.

Each slot is an independent ghost with its own replay-buffer reference,
position, velocity, cooldown, and collision sticky. Slots share the
per-instance lap recording (current_lap_buffer / prev_lap_buffer) and the
cross-instance global pool (re-uses GhostState's _ghost_module._global_lap_pool).

Differences from single-ghost (`GhostState`):
  - n_slots (default 14) ghosts simultaneously
  - distance-based teleport (|long_diff| > 500m → respawn ahead) instead of
    pass-triggered respawn
  - slot-wise pass detection with sign-flip + sticky to prevent double-fire
  - obs builder produces 14 × 9 = 126-dim sorted (7 ahead + 7 behind by
    |long_diff|) array with per-slot 9 dim layout (see features.py).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from morai_rl import ghost as _ghost_module   # access deque via attribute (resize-safe)
from morai_rl.ghost import (
    _append_lap_to_cache,
    _obb_overlap,
    PASS_WINDOW_FRONT_M,
    CAR_LENGTH_M,
    CAR_WIDTH_M,
)
from morai_rl.features import (
    MULTIGHOST_N_SLOTS,
    MULTIGHOST_N_SLOTS_AHEAD,
    MULTIGHOST_N_SLOTS_BEHIND,
    MULTIGHOST_DIMS_PER_SLOT,
    MULTIGHOST_OBS_DIM,
    MULTIGHOST_RADIUS_M,
)

def _wrap_to_half_static(d: float, length: float) -> float:
    """Closed-loop shortest-arc signed wrap to [-L/2, +L/2]. Module-level
    twin of MultiGhostState._wrap_to_half so the stateless builder below
    doesn't need a class instance."""
    L = max(float(length), 1.0)
    half = 0.5 * L
    return ((float(d) + half) % L) - half


def build_realcar_ghost_obs(
    ego_x: float, ego_y: float, ego_yaw_rad: float,
    ego_progress: float, ego_lateral_offset: float,
    ego_v_fwd_mps: float, ego_v_lat_mps: float,
    ego_track_tangent_rad: Optional[float],
    other_cars: List[dict],
    radius_m: float,
    track_length_m: float,
) -> np.ndarray:
    """Stateless 126-dim ghost-layout obs built from real opponent cars.

    Drop-in obs replacement for MultiGhostState.get_obs(): same 14-slot layout,
    same 9-dim per-slot encoding (`_fill_slot`), same sort order (7 ahead +
    7 behind by abs(long_diff)). Used in 1vN multi-car training where the
    14-slot ghost layout the state critic was trained on is filled from
    REAL opponent vehicle positions instead of the lap-recording simulator.

    other_cars: list of dicts with keys
      - x, y          (m, world)
      - yaw_rad       (rad, world)
      - progress      (0..1, normalized track progress)
      - lateral_offset (m, signed; left positive)
      - velocity_mps  (m/s, opponent forward speed in track frame)

    Out-of-radius cars (|long_diff| > radius_m) are dropped, matching the
    multi_ghost training-time radius window.
    """
    active = []
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    v_fwd = float(ego_v_fwd_mps)
    v_lat = float(ego_v_lat_mps)
    world_vx = v_fwd * cos_y - v_lat * sin_y
    world_vy = v_fwd * sin_y + v_lat * cos_y
    if ego_track_tangent_rad is not None:
        ct = math.cos(ego_track_tangent_rad)
        st = math.sin(ego_track_tangent_rad)
        ego_v_s = world_vx * ct + world_vy * st
        ego_v_d = -world_vx * st + world_vy * ct
    else:
        ego_v_s = v_fwd
        ego_v_d = v_lat

    ego_lat = float(ego_lateral_offset)
    for car in other_cars:
        gx = float(car['x'])
        gy = float(car['y'])
        gyaw = float(car.get('yaw_rad', 0.0))
        gprog = float(car['progress'])
        glat = float(car.get('lateral_offset', 0.0))
        gvel = float(car.get('velocity_mps', 0.0))

        long_diff = _wrap_to_half_static(
            (gprog - float(ego_progress)) * float(track_length_m),
            float(track_length_m))
        if abs(long_diff) > float(radius_m):
            continue

        lat_diff = glat - ego_lat
        dx = gx - float(ego_x)
        dy = gy - float(ego_y)
        rel_x = cos_y * dx + sin_y * dy
        rel_y = -sin_y * dx + cos_y * dy
        rel_yaw = ((gyaw - ego_yaw_rad + math.pi)
                   % (2.0 * math.pi)) - math.pi

        ghost_v_s = gvel
        ghost_v_d = 0.0
        rel_v_long = ego_v_s - ghost_v_s
        rel_v_lat = ghost_v_d - ego_v_d

        if long_diff > 0 and rel_v_long > 0.1:
            ttc = long_diff / rel_v_long
        elif long_diff < 0 and rel_v_long < -0.1:
            ttc = abs(long_diff) / abs(rel_v_long)
        else:
            ttc = 10.0

        active.append({
            'long_diff': long_diff,
            'lat_diff': lat_diff,
            'rel_v_long': rel_v_long,
            'rel_v_lat': rel_v_lat,
            'rel_x': rel_x,
            'rel_y': rel_y,
            'ttc': min(ttc, 10.0),
            'rel_yaw': rel_yaw,
        })

    ahead = sorted(
        [d for d in active if d['long_diff'] >= 0],
        key=lambda x: abs(x['long_diff']),
    )[:MULTIGHOST_N_SLOTS_AHEAD]
    behind = sorted(
        [d for d in active if d['long_diff'] < 0],
        key=lambda x: abs(x['long_diff']),
    )[:MULTIGHOST_N_SLOTS_BEHIND]

    out = np.zeros(MULTIGHOST_OBS_DIM, dtype=np.float32)
    for i, d in enumerate(ahead):
        MultiGhostState._fill_slot(out, i, d)
    for i, d in enumerate(behind):
        MultiGhostState._fill_slot(out, MULTIGHOST_N_SLOTS_AHEAD + i, d)
    return out


@dataclass
class GhostSlot:
    """Single ghost slot state. Owned by MultiGhostState; not used standalone."""

    active: bool = False                            # disabled when matchup < n_slots

    # Source lap (replay-buffer reference)
    _active_lap_buffer: Optional[List] = None
    ghost_buffer_index: Optional[float] = None
    ghost_lifetime_steps: int = 0

    # Position / velocity (None when slot empty)
    ghost_x: Optional[float] = None
    ghost_y: Optional[float] = None
    ghost_yaw: Optional[float] = None
    ghost_progress: Optional[float] = None
    ghost_lateral_offset: Optional[float] = None
    # velocity_factor ∈ [0, 1]: fraction of original lap's local speed.
    # Ghost speed at each segment = factor × dist(p_i, p_{i+1}) × fps.
    velocity_factor: float = 1.0
    # Cached per-segment speed (m/s) — set by _advance_slot for obs use.
    ghost_velocity_mps: Optional[float] = None

    # Stickies (per current ghost incarnation; cleared on respawn)
    collided_with_current: bool = False
    passed_current: bool = False                    # one-shot pass reward guard
    prev_long_diff: Optional[float] = None          # for sign-flip pass detection

    # Cooldown after expire (suppresses immediate respawn)
    cooldown_remaining: int = 0


@dataclass
class MultiGhostState:
    """Per-instance multi-ghost scheduler. Holds n_slots independent ghosts."""

    track_length_m: float
    n_slots: int = MULTIGHOST_N_SLOTS               # 14

    # Matchup: number of slots currently enabled (0..n_slots, set externally per episode)
    n_active: int = 0

    # Per-instance lap recording. clean_lap_pool accumulates ALL clean laps
    # (no maxlen) — old laps preserved for ghost trajectory diversity.
    current_lap_buffer: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    clean_lap_pool: List[List[Tuple[float, float, float, float, float]]] = field(default_factory=list)
    last_progress: Optional[float] = None
    cumulative_in_lap: float = 0.0
    lap_just_completed: bool = False

    # Per-slot state
    slots: List[GhostSlot] = field(default_factory=list)

    # Config (mirrored from yaml at init)
    fps: float = 30.0
    min_lap_seconds: float = 70.0
    use_obb: bool = True
    car_length_m: float = CAR_LENGTH_M
    car_width_m: float = CAR_WIDTH_M
    use_global_pool: bool = True
    own_pool_weight: float = 0.3
    lateral_offset_m: float = 0.0

    # Speed-scaled distances (re-computed per update() from ego_speed):
    #   radius_m       = max(ego_speed × radius_factor_s, radius_floor_m)
    #   teleport_min_m = radius × teleport_min_factor
    #   teleport_max_m = radius × teleport_max_factor
    # The fields below hold the *current tick's* values; update() refreshes them.
    radius_factor_s: float = 5.0          # 5 sec lookahead horizon
    radius_floor_m: float = 50.0          # low-speed floor
    teleport_min_factor: float = 0.5      # spawn min = radius × 0.5
    teleport_max_factor: float = 1.0      # spawn max = radius × 1.0 (within radius)
    radius_m: float = 50.0                # filled per-tick
    teleport_min_ahead_m: float = 25.0    # filled per-tick
    teleport_max_ahead_m: float = 50.0    # filled per-tick
    per_slot_cooldown_steps: int = 30
    max_lifetime_steps: int = 1000        # safety net for stale ahead slots

    # Dynamic ghost: each spawned ghost gets a velocity_factor ∈
    # [factor_min, factor_max] (fraction of cached lap's recorded speed at
    # each segment). Ensures trajectory physics consistency: ghost can't
    # move faster than the original driver did at that point. When False →
    # static ghost (velocity_factor=0).
    use_dynamic: bool = True
    velocity_factor_min: float = 0.5      # ghost speed = 50% of original
    velocity_factor_max: float = 1.0      # ghost speed = 100% of original

    # Metrics
    n_ghosts_sampled: int = 0
    n_static_ghosts_seeded: int = 0
    n_ghost_collisions: int = 0
    n_ghost_passes: int = 0
    # Lap cleanness — dirty laps are dropped on commit (not pushed to
    # prev_lap_buffer or global pool). Set via mark_lap_dirty() from env.py
    # when wall contact / off-track happens during the in-progress lap.
    lap_dirty: bool = False
    n_dirty_laps_dropped: int = 0
    n_clean_laps_committed: int = 0
    n_total_laps_completed: int = 0   # cumulative in_lap crossings (clean+dirty+too-short)

    def __post_init__(self):
        # Lazy-create slot list. Idempotent if user constructed with explicit slots.
        if not self.slots:
            self.slots = [GhostSlot() for _ in range(int(self.n_slots))]

    # ───────────────────────── public API ─────────────────────────────

    def set_active_n_ghosts(self, n: int) -> None:
        """Enable the first n slots (matchup distribution). Disables the rest
        and expires their ghosts so they stop appearing in obs/reward."""
        n = max(0, min(int(n), self.n_slots))
        self.n_active = n
        for i, slot in enumerate(self.slots):
            was_active = slot.active
            slot.active = (i < n)
            if was_active and not slot.active:
                self._expire_slot(slot)
                slot.cooldown_remaining = 0  # disabled — no auto-respawn

    def reset_episode(self) -> None:
        """Reset on episode boundary. Keeps prev_lap_buffer + global pool."""
        self.current_lap_buffer = []
        self.last_progress = None
        self.cumulative_in_lap = 0.0
        self.lap_dirty = False
        for slot in self.slots:
            self._expire_slot(slot)
            slot.cooldown_remaining = 0  # immediate spawn allowed at episode start

    def seed_static_ghost(self,
                          ghost_x: float, ghost_y: float, ghost_yaw: float,
                          ghost_progress: float,
                          ghost_lateral_offset: float = 0.0) -> bool:
        """Place one stationary ghost into the first active slot.

        Used by the manual-spawn curriculum to guarantee that, once at least
        one clean lap exists, a new episode can start with a static obstacle
        ahead of the selected spawn point. Returns False for 1v0 episodes.
        """
        slot = None
        for candidate in self.slots:
            if candidate.active:
                slot = candidate
                break
        if slot is None:
            return False
        slot._active_lap_buffer = None
        slot.ghost_buffer_index = None
        slot.ghost_lifetime_steps = 0
        slot.ghost_x = float(ghost_x)
        slot.ghost_y = float(ghost_y)
        slot.ghost_yaw = float(ghost_yaw)
        slot.ghost_progress = float(ghost_progress) % 1.0
        slot.ghost_lateral_offset = float(ghost_lateral_offset)
        slot.velocity_factor = 0.0
        slot.ghost_velocity_mps = 0.0
        slot.collided_with_current = False
        slot.passed_current = False
        slot.prev_long_diff = None
        slot.cooldown_remaining = 0
        self.n_ghosts_sampled += 1
        self.n_static_ghosts_seeded += 1
        return True

    def mark_lap_dirty(self) -> None:
        """Tag the in-progress lap as dirty. Called by env.py when ego hits a
        wall, goes off-track, or any other event that makes the lap's
        recorded trajectory unsuitable as a future ghost path. On the next
        lap commit, dirty laps are dropped silently (not pushed to
        prev_lap_buffer or global pool)."""
        self.lap_dirty = True

    def update(self, ego_x: float, ego_y: float, ego_yaw: float,
               ego_progress: float, ego_lateral_offset: float = 0.0,
               ego_speed_mps: float = 0.0) -> None:
        """Per-step update. Records ego, detects lap completion, advances dynamic
        ghosts, checks distance-based teleport, respawns expired slots."""
        # 0. Refresh speed-scaled distances for this tick.
        speed = max(0.0, float(ego_speed_mps or 0.0))
        radius = max(speed * self.radius_factor_s, self.radius_floor_m)
        self.radius_m = radius
        self.teleport_min_ahead_m = radius * self.teleport_min_factor
        self.teleport_max_ahead_m = radius * self.teleport_max_factor

        # 1. Accumulate per-step delta with wrap handling (mirror GhostState)
        if self.last_progress is not None:
            delta = (ego_progress - self.last_progress + 1.0) % 1.0
            if delta < 0.5:
                self.cumulative_in_lap += delta

        # 2. Lap completion → append to clean_lap_pool (CLEAN laps only)
        min_points = int(self.min_lap_seconds * self.fps)
        if self.cumulative_in_lap >= 1.0:
            self.n_total_laps_completed += 1   # ANY lap completion (clean+dirty+short)
            if len(self.current_lap_buffer) >= min_points and not self.lap_dirty:
                # Clean lap → keep all (per-instance pool grows unbounded)
                committed = list(self.current_lap_buffer)
                self.clean_lap_pool.append(committed)
                self.lap_just_completed = True
                self.n_clean_laps_committed += 1
                if self.use_global_pool:
                    # Run-level broadcast: all instances of this run share laps
                    _ghost_module._global_lap_pool.append(committed)
                    _append_lap_to_cache(committed)
            elif self.lap_dirty:
                # Dirty lap (wall / off-track) → drop silently, don't pollute pool
                self.n_dirty_laps_dropped += 1
            self.current_lap_buffer = []
            self.cumulative_in_lap -= 1.0
            self.lap_dirty = False     # reset for next lap

        # 3. Append current ego point
        self.current_lap_buffer.append(
            (ego_x, ego_y, ego_yaw, ego_progress, ego_lateral_offset))
        self.last_progress = ego_progress

        # 4. Per-slot updates (independent)
        for slot in self.slots:
            if not slot.active:
                continue
            # 4a. Advance dynamic ghost along source-lap buffer (skip when static)
            if self.use_dynamic and slot.ghost_x is not None:
                self._advance_slot(slot)
            # 4b. Expire trigger:
            #     - BEHIND: long_diff < -radius (ego overtook by enough)
            #     - AHEAD: never expire from distance — let ghost stay even
            #       when out of radius (obs filter hides it; comes back when
            #       ego accelerates or ghost falls back).
            #     - SAFETY: max_lifetime_steps caps stale slots.
            if slot.ghost_x is not None and slot.ghost_progress is not None:
                long_diff = self._wrap_to_half(
                    (slot.ghost_progress - ego_progress) * self.track_length_m)
                if long_diff < -self.radius_m:
                    self._expire_slot(slot)
                elif (self.max_lifetime_steps > 0
                      and slot.ghost_lifetime_steps > self.max_lifetime_steps):
                    self._expire_slot(slot)
            # 4c. Cooldown countdown / respawn
            if slot.cooldown_remaining > 0:
                slot.cooldown_remaining -= 1
            elif slot.ghost_x is None:
                self._sample_slot(slot, ego_progress)

    def get_obs(self,
                ego_x: float, ego_y: float, ego_yaw_rad: float,
                ego_progress: float,
                ego_lateral_offset: float = 0.0,
                ego_speed_forward_mps: float = 0.0,
                ego_speed_lateral_mps: float = 0.0,
                ego_track_tangent_rad: Optional[float] = None) -> np.ndarray:
        """Build 126-dim sorted slot obs (14 × 9).

        Slot layout: [A1..A7, B1..B7] flat. Within ahead/behind, sorted by
        abs(long_diff) ascending. Empty slots filled with zeros.

        ego_speed_forward/lateral_mps: body-frame velocities (vinfo['vx'],
        vinfo['vy']). Both are needed to correctly project ego velocity into
        the Frenet (s, d) frame — historically only vx was passed, dropping
        the lateral component during cornering / slip.

        ego_track_tangent_rad: ego's track tangent direction (rad). Used to
        decompose ego velocity into track-frame (s, d) components. If None,
        approximates (s, d) as body-frame (vx, vy) (assume aligned).
        """
        # Compute per-active-ghost obs dict
        active_obs = []
        for slot in self.slots:
            if not slot.active or slot.ghost_x is None:
                continue
            d = self._compute_slot_obs(
                slot, ego_x, ego_y, ego_yaw_rad, ego_progress,
                ego_lateral_offset,
                ego_speed_forward_mps, ego_speed_lateral_mps,
                ego_track_tangent_rad)
            # Filter by radius window
            if abs(d['long_diff']) > self.radius_m:
                continue
            active_obs.append(d)

        # Sort: ahead (long_diff >= 0) and behind (long_diff < 0), by abs
        ahead = sorted(
            [d for d in active_obs if d['long_diff'] >= 0],
            key=lambda x: abs(x['long_diff'])
        )[:MULTIGHOST_N_SLOTS_AHEAD]
        behind = sorted(
            [d for d in active_obs if d['long_diff'] < 0],
            key=lambda x: abs(x['long_diff'])
        )[:MULTIGHOST_N_SLOTS_BEHIND]

        out = np.zeros(MULTIGHOST_OBS_DIM, dtype=np.float32)
        for i, d in enumerate(ahead):
            self._fill_slot(out, i, d)
        for i, d in enumerate(behind):
            self._fill_slot(out, MULTIGHOST_N_SLOTS_AHEAD + i, d)
        return out

    def step_reward(self,
                    ego_x: float, ego_y: float, ego_yaw: float,
                    ego_progress: float, ego_speed_kmh: float,
                    w_collision: float, w_collision_kmh: float,
                    w_passing: float,
                    w_overlap_collision: float = 0.0,
                    w_overlap_collision_kmh: float = 0.0,
                    overlap_penalty_cap: float = 0.0) -> Tuple[float, dict]:
        """Aggregated collision + pass reward across all active slots.

        Collision: per-slot first-touch penalty plus optional persistent
        overlap penalty while the same ghost remains under ego.
        Pass: per-slot one-shot via `passed_current` sticky + sign-flip.
        Both stickies clear when slot expires (distance teleport or out-of-radius).
        """
        total_delta = 0.0
        info = {
            'multighost_overlap_count': 0,
            'multighost_collision_count': 0,
            'multighost_pass_count': 0,
            'multighost_collision_penalty': 0.0,
            'multighost_overlap_penalty': 0.0,
            'multighost_passing_reward': 0.0,
        }
        for slot in self.slots:
            if not slot.active or slot.ghost_x is None:
                continue
            # Collision (OBB)
            if self.use_obb:
                collided = _obb_overlap(
                    ego_x, ego_y, ego_yaw, self.car_length_m, self.car_width_m,
                    slot.ghost_x, slot.ghost_y, slot.ghost_yaw or 0.0,
                    self.car_length_m, self.car_width_m)
            else:
                dist = math.hypot(slot.ghost_x - ego_x, slot.ghost_y - ego_y)
                collided = dist < 3.0
            if collided:
                info['multighost_overlap_count'] += 1
                if not slot.collided_with_current:
                    penalty = (
                        w_collision
                        + w_collision_kmh * (float(ego_speed_kmh) ** 2)
                    )
                    total_delta -= penalty
                    self.n_ghost_collisions += 1
                    info['multighost_collision_count'] += 1
                    info['multighost_collision_penalty'] += float(penalty)
                    slot.collided_with_current = True
                    # Ghost 충돌 → 이번 lap도 dirty (ghost trajectory pool에 안 올림)
                    self.lap_dirty = True
                elif w_overlap_collision or w_overlap_collision_kmh:
                    penalty = (
                        w_overlap_collision
                        + w_overlap_collision_kmh * (float(ego_speed_kmh) ** 2)
                    )
                    if overlap_penalty_cap > 0.0:
                        penalty = min(penalty, overlap_penalty_cap)
                    if penalty > 0.0:
                        total_delta -= penalty
                        info['multighost_overlap_penalty'] += float(penalty)

            # One-shot pass reward: original multi-ghost training semantics.
            # Do not reward driving through a ghost after contact; collision
            # already marks the slot dirty/sticky.
            if slot.ghost_progress is not None and not slot.passed_current:
                rel = (float(ego_progress) - float(slot.ghost_progress) + 1.0) % 1.0
                front_norm = PASS_WINDOW_FRONT_M / max(self.track_length_m, 1.0)
                if rel >= front_norm and rel < 0.5:
                    if not slot.collided_with_current:
                        total_delta += float(w_passing)
                        info['multighost_passing_reward'] += float(w_passing)
                        self.n_ghost_passes += 1
                        info['multighost_pass_count'] += 1
                        info['multighost_passing_reward'] += float(w_passing)
                    slot.passed_current = True

        return total_delta, info

    def stats(self) -> dict:
        n_alive = sum(1 for s in self.slots if s.active and s.ghost_x is not None)
        return {
            'multighost_n_active_slots': self.n_active,
            'multighost_n_alive': n_alive,
            'multighost_sampled': self.n_ghosts_sampled,
            'multighost_static_seeded': self.n_static_ghosts_seeded,
            'multighost_collisions': self.n_ghost_collisions,
            'multighost_passes': self.n_ghost_passes,
            'multighost_clean_pool_size': len(self.clean_lap_pool),
            'multighost_current_lap_size': len(self.current_lap_buffer),
            'multighost_clean_laps': self.n_clean_laps_committed,
            'multighost_dirty_laps_dropped': self.n_dirty_laps_dropped,
            'multighost_lap_dirty': self.lap_dirty,
        }

    # ───────────────────────── internals ──────────────────────────────

    def _wrap_to_half(self, d: float) -> float:
        """Closed-loop shortest-arc signed wrap to [-L/2, +L/2]."""
        L = self.track_length_m
        return ((d + L / 2.0) % L) - L / 2.0

    def _expire_slot(self, slot: GhostSlot) -> None:
        """Clear slot's ghost (cooldown then respawn). Stickies all reset."""
        slot._active_lap_buffer = None
        slot.ghost_buffer_index = None
        slot.ghost_lifetime_steps = 0
        slot.ghost_x = None
        slot.ghost_y = None
        slot.ghost_yaw = None
        slot.ghost_progress = None
        slot.ghost_lateral_offset = None
        slot.ghost_velocity_mps = None
        slot.collided_with_current = False
        slot.passed_current = False
        slot.prev_long_diff = None
        slot.cooldown_remaining = int(self.per_slot_cooldown_steps)

    def _advance_slot(self, slot: GhostSlot) -> None:
        """Walk slot's ghost along source-lap buffer at velocity_factor × local
        cached speed. Buffer wraps modulo len(buf) — closed-loop track. Local
        speed is derived from neighbor distance (dist × fps), preserving the
        original lap's per-segment timing."""
        if (slot.ghost_buffer_index is None
                or slot._active_lap_buffer is None):
            return
        buf = slot._active_lap_buffer
        N = len(buf)
        if N < 2:
            return
        factor = max(0.0, float(slot.velocity_factor or 0.0))
        if factor < 1e-6:
            slot.ghost_velocity_mps = 0.0   # frozen
            return

        cur_idx = int(slot.ghost_buffer_index) % N
        cur_frac = float(slot.ghost_buffer_index) - int(slot.ghost_buffer_index)
        # Local speed at current segment (m/s) — original lap's actual pace.
        p1, p2 = buf[cur_idx], buf[(cur_idx + 1) % N]
        local_speed = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * self.fps
        ghost_speed = factor * local_speed
        slot.ghost_velocity_mps = ghost_speed       # cached for obs / metrics
        d_per_step = ghost_speed / max(self.fps, 1.0)
        remaining = d_per_step

        # Walk wrapping around buffer end. Cap iterations to avoid infinite
        # loop on degenerate (zero-length) buffers.
        max_iters = N + 1
        iters = 0
        while remaining > 1e-6 and iters < max_iters:
            next_idx = (cur_idx + 1) % N
            p1, p2 = buf[cur_idx], buf[next_idx]
            seg_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if seg_dist < 1e-6:
                cur_idx = next_idx
                cur_frac = 0.0
                iters += 1
                continue
            seg_remain = seg_dist * (1.0 - cur_frac)
            if remaining < seg_remain:
                cur_frac += remaining / seg_dist
                remaining = 0.0
                break
            cur_idx = next_idx
            cur_frac = 0.0
            remaining -= seg_remain
            iters += 1

        slot.ghost_lifetime_steps += 1

        # Interpolate position / yaw / progress / lateral with modulo wrap
        next_idx = (cur_idx + 1) % N
        slot.ghost_buffer_index = cur_idx + cur_frac
        p1, p2 = buf[cur_idx], buf[next_idx]
        f = cur_frac
        plat1 = p1[4] if len(p1) >= 5 else 0.0
        plat2 = p2[4] if len(p2) >= 5 else 0.0
        slot.ghost_x = p1[0] + f * (p2[0] - p1[0])
        slot.ghost_y = p1[1] + f * (p2[1] - p1[1])
        pp_diff = (p2[3] - p1[3] + 1.0) % 1.0
        slot.ghost_progress = (p1[3] + f * pp_diff) % 1.0
        slot.ghost_yaw = p1[2]   # piecewise constant (interp would need angle wrap)
        slot.ghost_lateral_offset = plat1 + f * (plat2 - plat1)

    def _sample_slot(self, slot: GhostSlot, ego_progress: float) -> None:
        """Spawn a ghost in this slot at a random distance ahead of ego.

        Uses dynamic teleport_min/max_ahead_m (set per-tick by update()).
        Source pool: own clean_lap_pool (list of laps) ∪ global pool. Each
        spawned ghost gets a velocity_factor ∈ [factor_min, factor_max] and
        moves at factor × local original lap speed (per segment)."""
        own_available = bool(self.clean_lap_pool)
        global_available = bool(self.use_global_pool and len(_ghost_module._global_lap_pool) > 0)
        if not own_available and not global_available:
            return

        use_own = (own_available
                   and (not global_available
                        or random.random() < self.own_pool_weight))
        if use_own:
            laps = list(self.clean_lap_pool)
        else:
            laps = list(_ghost_module._global_lap_pool)

        min_norm = self.teleport_min_ahead_m / max(self.track_length_m, 1.0)
        max_norm = self.teleport_max_ahead_m / max(self.track_length_m, 1.0)

        candidates = []
        for lap in laps:
            for idx, entry in enumerate(lap):
                if len(entry) >= 5:
                    px, py, pyaw, pprog, plat = entry[:5]
                else:
                    px, py, pyaw, pprog = entry[:4]
                    plat = 0.0
                rel = (pprog - ego_progress + 1.0) % 1.0
                if min_norm <= rel <= max_norm:
                    candidates.append((lap, idx, px, py, pyaw, pprog, plat))
        if not candidates:
            return

        pick = random.choice(candidates)
        lap_ref, idx, px, py, pyaw, pprog, plat = pick
        slot._active_lap_buffer = lap_ref
        slot.ghost_buffer_index = float(idx)
        slot.ghost_lifetime_steps = 0
        if self.use_dynamic:
            # Sample velocity factor — ghost will move at factor × local
            # cached speed at each segment (preserves trajectory physics).
            slot.velocity_factor = random.uniform(
                float(self.velocity_factor_min),
                float(self.velocity_factor_max))
        else:
            slot.velocity_factor = 0.0   # static ghost — stays at spawn
        if self.lateral_offset_m > 0.0:
            off = random.uniform(-self.lateral_offset_m, self.lateral_offset_m)
            nx = -math.sin(pyaw)
            ny = math.cos(pyaw)
            px = px + off * nx
            py = py + off * ny
            plat = plat + off
        slot.ghost_x = px
        slot.ghost_y = py
        slot.ghost_yaw = pyaw
        slot.ghost_progress = pprog
        slot.ghost_lateral_offset = plat
        slot.collided_with_current = False
        slot.passed_current = False
        slot.prev_long_diff = None
        self.n_ghosts_sampled += 1

    def _compute_slot_obs(self, slot: GhostSlot,
                          ego_x: float, ego_y: float, ego_yaw_rad: float,
                          ego_progress: float, ego_lat: float,
                          ego_v_fwd: float, ego_v_lat: float,
                          ego_tangent_rad: Optional[float]) -> dict:
        """Compute per-slot 9-dim raw values (before normalization).

        ego_v_fwd, ego_v_lat are body-frame (vinfo['vx'], vinfo['vy']). Both
        must be propagated through body→world→track frame to produce correct
        Frenet-frame ego velocity (s, d). Earlier code dropped vy → coner /
        slip cases under-represented ego lateral motion.
        """
        # Frenet
        long_diff = self._wrap_to_half(
            (slot.ghost_progress - ego_progress) * self.track_length_m)
        ph_lat = float(slot.ghost_lateral_offset or 0.0)
        lat_diff = ph_lat - float(ego_lat)

        # Cartesian (ego frame)
        dx = slot.ghost_x - ego_x
        dy = slot.ghost_y - ego_y
        cos_y = math.cos(ego_yaw_rad)
        sin_y = math.sin(ego_yaw_rad)
        rel_x = cos_y * dx + sin_y * dy
        rel_y = -sin_y * dx + cos_y * dy
        rel_yaw = ((slot.ghost_yaw or 0.0) - ego_yaw_rad + math.pi) \
                  % (2.0 * math.pi) - math.pi

        # Velocity in track frame.
        # Ghost moves along track tangent at its position → ghost_v_s = velocity, ghost_v_d = 0
        ghost_v_s = float(slot.ghost_velocity_mps or 0.0)
        ghost_v_d = 0.0
        # Ego body→world→track. world_v = R(ego_yaw) · body_v, then project
        # onto (tangent, normal) at the track point under ego.
        v_fwd = float(ego_v_fwd)
        v_lat = float(ego_v_lat)
        world_vx = v_fwd * cos_y - v_lat * sin_y
        world_vy = v_fwd * sin_y + v_lat * cos_y
        if ego_tangent_rad is not None:
            ct = math.cos(ego_tangent_rad)
            st = math.sin(ego_tangent_rad)
            ego_v_s =  world_vx * ct + world_vy * st
            ego_v_d = -world_vx * st + world_vy * ct
        else:
            # Fallback: assume ego aligned with track tangent → no rotation
            ego_v_s = v_fwd
            ego_v_d = v_lat

        # Sign convention: positive rel_v_long = ego closing on ghost ahead
        rel_v_long = ego_v_s - ghost_v_s
        rel_v_lat = ghost_v_d - ego_v_d

        # TTC: closing-rate based (proper, unlike single-ghost's ego_v approx)
        if long_diff > 0 and rel_v_long > 0.1:
            ttc = long_diff / rel_v_long
        elif long_diff < 0 and rel_v_long < -0.1:
            ttc = abs(long_diff) / abs(rel_v_long)
        else:
            ttc = 10.0

        return {
            'long_diff': long_diff,
            'lat_diff': lat_diff,
            'rel_v_long': rel_v_long,
            'rel_v_lat': rel_v_lat,
            'rel_x': rel_x,
            'rel_y': rel_y,
            'ttc': min(ttc, 10.0),
            'rel_yaw': rel_yaw,
        }

    @staticmethod
    def _fill_slot(out: np.ndarray, slot_idx: int, d: dict) -> None:
        """Write 9-dim normalized values into the flat obs at slot_idx."""
        off = slot_idx * MULTIGHOST_DIMS_PER_SLOT
        out[off + 0] = d['long_diff'] / 100.0
        out[off + 1] = d['lat_diff'] / 3.0
        out[off + 2] = d['rel_v_long'] / 30.0
        out[off + 3] = d['rel_v_lat'] / 10.0
        out[off + 4] = d['rel_x'] / 50.0
        out[off + 5] = d['rel_y'] / 50.0
        out[off + 6] = min(d['ttc'] / 3.0, 3.0)
        out[off + 7] = d['rel_yaw']
        out[off + 8] = 1.0   # exists
