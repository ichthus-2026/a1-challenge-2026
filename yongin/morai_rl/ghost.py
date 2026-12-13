"""Ghost obstacle: virtual static car that lives only in obs + reward.

Per-instance state:
  - current_lap_buffer: list[(x, y, yaw, track_progress)] of ego positions in
    the current (in-progress) lap.
  - prev_lap_buffer:    snapshot of the last fully-completed lap.
  - ghost: current active ghost (x, y, yaw, track_progress) sampled from
    prev_lap_buffer (or the cross-instance global pool).

Cross-instance sharing:
  - _global_lap_pool: module-level deque of recent completed laps from ANY
    instance. Whenever an instance commits a real lap, it pushes a copy here.
  - When use_global_pool=True, _sample_ghost can draw from this pool with
    probability (1 - own_pool_weight). Helps cold-start instances and
    diversifies ghost positions.
"""
from __future__ import annotations

import json
import math
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


# Module-level pool of completed laps shared across all GhostState instances
# in this process. Each entry is a list of (x, y, yaw, prog, lat) tuples.
_global_lap_pool: deque = deque(maxlen=20)

# Disk cache: persistent JSONL file accumulating every committed lap across
# training runs. Loaded on startup so cold-start instances have ghosts to
# spawn from before completing their own first lap. The lock serializes
# concurrent appends — env steps run in a ThreadPoolExecutor, so without
# it 56 simultaneous writes interleave and corrupt the JSONL.
_disk_cache_path: Optional[Path] = None
_disk_cache_lock: threading.Lock = threading.Lock()


def reset_global_lap_pool():
    """Clear the cross-instance lap pool. Call on training restart if needed."""
    _global_lap_pool.clear()


def _resize_global_pool(new_size: int):
    """Replace _global_lap_pool with a deque of new maxlen, preserving items."""
    global _global_lap_pool
    items = list(_global_lap_pool)[-new_size:]
    _global_lap_pool = deque(items, maxlen=int(new_size))


def configure_disk_cache(cache_dir: str | Path | None,
                         load_n: int = 100,
                         pool_size: int = 100) -> int:
    """Configure the cross-run disk cache. Sets the path, resizes the global
    pool, and loads up to load_n most recent laps from disk into the pool.

    cache_dir=None disables the cache entirely. Returns number of laps loaded.
    """
    global _disk_cache_path
    _resize_global_pool(pool_size)
    if cache_dir is None:
        _disk_cache_path = None
        return 0
    cache_path = Path(cache_dir) / "laps.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _disk_cache_path = cache_path
    if not cache_path.exists():
        return 0
    # Tail-read: keep last load_n complete laps using a bounded deque.
    bounded: deque = deque(maxlen=int(load_n))
    try:
        with cache_path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lap = [tuple(p) for p in raw]
                bounded.append(lap)
    except OSError:
        return 0
    for lap in bounded:
        _global_lap_pool.append(lap)
    return len(bounded)


def _append_lap_to_cache(lap: List[Tuple]) -> None:
    """Append a committed lap to the JSONL disk cache. No-op if disabled.
    The lock guards against interleaved writes from the env-step thread pool.
    """
    if _disk_cache_path is None:
        return
    with _disk_cache_lock:
        try:
            with _disk_cache_path.open("a") as f:
                json.dump([list(p) for p in lap], f)
                f.write("\n")
        except OSError:
            pass  # cache failure must not break training


# 8-dim ghost obs (Frenet + ego frame + lookahead + exists):
#   0: long_diff/100              — Frenet S (track-along forward distance)
#   1: lateral_diff/3              — Frenet D (signed lateral wrt centerline)
#   2: dist_3d/50                  — euclidean distance (cartesian helper)
#   3: ttc/3                       — long_diff / max(ego_v_forward, 1.0)
#   4: rel_x_ego/50                — ego-frame forward (Cartesian helper)
#   5: rel_y_ego/50                — ego-frame lateral (Cartesian helper)
#   6: rel_yaw                     — ghost_yaw - ego_yaw, wrapped to [-π, π]
#   7: exists                      — 0/1 binary
GHOST_OBS_DIM = 8
HIT_RADIUS_M = 3.0       # legacy circle fallback (unused when OBB is on)
PASS_WINDOW_FRONT_M = 40.0
PASS_WINDOW_REAR_M = -20.0
MIN_AHEAD_M = 15.0   # ghost must be at least 15m ahead of ego when sampled
MAX_AHEAD_M = 60.0   # ghost must be within 60m so ego meets it quickly
CAR_LENGTH_M = 3.929   # ego length: CAR_FRONT_M(2.35+0.929) + CAR_REAR_M(0.65)
CAR_WIDTH_M = 1.703    # ego width (live_monitor CAR_HALF_WIDTH_M * 2)


def _obb_overlap(ax: float, ay: float, ayaw: float, alen: float, awid: float,
                 bx: float, by: float, byaw: float, blen: float, bwid: float) -> bool:
    """SAT-based overlap test for two oriented bounding boxes (rectangles).

    Each box is centered at (cx, cy), oriented by yaw, with full length/width
    along its forward / lateral axes.
    """
    ca, sa = math.cos(ayaw), math.sin(ayaw)
    cb, sb = math.cos(byaw), math.sin(byaw)
    a_half = (alen * 0.5, awid * 0.5)
    b_half = (blen * 0.5, bwid * 0.5)
    # 4 candidate separating axes: forward & lateral of each box
    axes = ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb))
    for nx, ny in axes:
        pa = ax * nx + ay * ny
        pb = bx * nx + by * ny
        ra = (abs(a_half[0] * (nx * ca + ny * sa))
              + abs(a_half[1] * (-nx * sa + ny * ca)))
        rb = (abs(b_half[0] * (nx * cb + ny * sb))
              + abs(b_half[1] * (-nx * sb + ny * cb)))
        if abs(pa - pb) > ra + rb:
            return False
    return True


@dataclass
class GhostState:
    """Per-instance ghost obstacle scheduler."""

    track_length_m: float

    # Buffers: (x, y, yaw, track_progress, lateral_offset_signed)
    current_lap_buffer: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    prev_lap_buffer: List[Tuple[float, float, float, float, float]] = field(default_factory=list)

    # Active ghost
    ghost_x: Optional[float] = None
    ghost_y: Optional[float] = None
    ghost_yaw: Optional[float] = None
    ghost_progress: Optional[float] = None
    ghost_lateral_offset: Optional[float] = None

    # Internal state
    last_progress: Optional[float] = None
    last_total_progress: float = 0.0
    cumulative_in_lap: float = 0.0  # progress travelled since last lap-completion

    # Metrics
    n_ghosts_sampled: int = 0
    n_ghost_collisions: int = 0
    n_ghost_passes: int = 0

    # Set True for one step right after a real lap was committed to prev_lap_buffer.
    # Consumer (env.py) reads + clears it.
    lap_just_completed: bool = False

    # Stickies for the currently-active ghost; cleared on respawn.
    collided_with_current: bool = False

    # Config knobs (mirrored from yaml at init)
    hit_radius_m: float = HIT_RADIUS_M     # legacy circle radius (unused if use_obb)
    pass_window_front_m: float = PASS_WINDOW_FRONT_M
    pass_window_rear_m: float = PASS_WINDOW_REAR_M
    min_ahead_m: float = MIN_AHEAD_M
    max_ahead_m: float = MAX_AHEAD_M
    fps: float = 30.0
    min_lap_seconds: float = 70.0  # shortest plausible lap → buffer-size sanity
    use_obb: bool = True            # OBB (rectangle) collision instead of circle
    car_length_m: float = CAR_LENGTH_M
    car_width_m: float = CAR_WIDTH_M
    use_global_pool: bool = True    # share completed laps across all instances
    own_pool_weight: float = 0.3    # 0.3 = 30% own lap, 70% global pool diversity
    cooldown_steps: int = 50        # post-pass quiet steps before next ghost appears
    _cooldown_remaining: int = 0    # internal countdown
    lateral_offset_m: float = 0.0   # ± random track-perpendicular offset on sample
                                    # (breaks racing-line head-on collisions)

    # ── Dynamic ghost ────────────────────────────────────────────────
    # When use_dynamic=True the ghost moves along its source-lap buffer
    # at a per-spawn random velocity (overtaking scenario). When False
    # the ghost is static at the sampled point (legacy behaviour).
    use_dynamic: bool = False
    velocity_min_mps: float = 11.1     # 40 km/h
    velocity_max_mps: float = 27.8     # 100 km/h
    max_lifetime_steps: int = 300      # 30s @ 10Hz expire cap
    ghost_velocity_mps: Optional[float] = None
    ghost_buffer_index: Optional[float] = None    # float for sub-step interpolation
    ghost_lifetime_steps: int = 0
    _active_lap_buffer: Optional[List] = None     # ref to lap the ghost is travelling

    def reset_episode(self):
        """Reset on episode boundary. Keep prev_lap_buffer + global pool, but
        clear the active ghost — ego respawns at a different progress, so
        the previous ghost is stale and pointless to keep around."""
        self.current_lap_buffer = []
        self.last_progress = None
        self.cumulative_in_lap = 0.0
        # Clear active ghost and cooldown — fresh sample on first update()
        # of the new episode (subject to global / prev_lap availability).
        self.ghost_x = None
        self.ghost_y = None
        self.ghost_yaw = None
        self.ghost_progress = None
        self.ghost_lateral_offset = None
        self.collided_with_current = False
        self._cooldown_remaining = 0
        # Dynamic ghost state
        self.ghost_velocity_mps = None
        self.ghost_buffer_index = None
        self.ghost_lifetime_steps = 0
        self._active_lap_buffer = None

    def _expire_ghost(self):
        """Clear the active ghost and start cooldown until next spawn."""
        self.ghost_x = None
        self.ghost_y = None
        self.ghost_yaw = None
        self.ghost_progress = None
        self.ghost_lateral_offset = None
        self.ghost_velocity_mps = None
        self.ghost_buffer_index = None
        self._active_lap_buffer = None
        self.ghost_lifetime_steps = 0
        self.collided_with_current = False
        self._cooldown_remaining = int(self.cooldown_steps)

    def _advance_ghost(self):
        """Walk the dynamic ghost along its source-lap buffer at its
        current velocity. Expire on buffer end or lifetime cap."""
        if (not self.use_dynamic
                or self.ghost_buffer_index is None
                or self._active_lap_buffer is None
                or self.ghost_velocity_mps is None):
            return
        d_per_step = float(self.ghost_velocity_mps) / max(self.fps, 1.0)
        cur_idx = int(self.ghost_buffer_index)
        cur_frac = float(self.ghost_buffer_index) - cur_idx
        remaining = d_per_step
        buf = self._active_lap_buffer

        while remaining > 1e-6 and cur_idx < len(buf) - 1:
            p1, p2 = buf[cur_idx], buf[cur_idx + 1]
            seg_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if seg_dist < 1e-6:
                cur_idx += 1
                cur_frac = 0.0
                continue
            seg_remain = seg_dist * (1.0 - cur_frac)
            if remaining < seg_remain:
                cur_frac += remaining / seg_dist
                remaining = 0.0
                break
            cur_idx += 1
            cur_frac = 0.0
            remaining -= seg_remain

        self.ghost_lifetime_steps += 1
        lifetime_exceeded = (
            self.max_lifetime_steps > 0
            and self.ghost_lifetime_steps >= self.max_lifetime_steps)
        if cur_idx >= len(buf) - 1 or lifetime_exceeded:
            self._expire_ghost()
            return

        # Interpolate position / yaw / progress / lateral
        self.ghost_buffer_index = cur_idx + cur_frac
        p1, p2 = buf[cur_idx], buf[cur_idx + 1]
        f = cur_frac
        # Backward compat: 4-tuple buffers (no lateral) still work
        plat1 = p1[4] if len(p1) >= 5 else 0.0
        plat2 = p2[4] if len(p2) >= 5 else 0.0
        self.ghost_x = p1[0] + f * (p2[0] - p1[0])
        self.ghost_y = p1[1] + f * (p2[1] - p1[1])
        pp_diff = (p2[3] - p1[3] + 1.0) % 1.0
        self.ghost_progress = (p1[3] + f * pp_diff) % 1.0
        self.ghost_yaw = p1[2]   # piecewise constant (interp would need angle wrap)
        self.ghost_lateral_offset = plat1 + f * (plat2 - plat1)

    def update(self, ego_x: float, ego_y: float, ego_yaw: float,
               ego_progress: float, ego_lateral_offset: float = 0.0):
        """Per-step update. Records ego, detects lap completion via cumulative
        in-lap progress (spawn-position invariant).

        ego_lateral_offset: ego's signed offset from track centerline (m).
        Stored in current_lap_buffer for later Frenet-frame ghost obs.
        """
        # 1. Accumulate per-step delta with wrap handling
        if self.last_progress is not None:
            delta = (ego_progress - self.last_progress + 1.0) % 1.0
            # Large delta = teleport/respawn (not real motion) — don't accumulate
            if delta < 0.5:
                self.cumulative_in_lap += delta

        # 2. Detect lap completion: travelled 1.0 cumulative since last lap
        min_points = int(self.min_lap_seconds * self.fps)
        if self.cumulative_in_lap >= 1.0:
            if len(self.current_lap_buffer) >= min_points:
                committed = list(self.current_lap_buffer)
                self.prev_lap_buffer = committed
                self.lap_just_completed = True
                if self.use_global_pool:
                    _global_lap_pool.append(committed)
                    _append_lap_to_cache(committed)
            self.current_lap_buffer = []
            self.cumulative_in_lap -= 1.0  # rollover, keep remainder

        # 3. Append current
        self.current_lap_buffer.append(
            (ego_x, ego_y, ego_yaw, ego_progress, ego_lateral_offset))
        self.last_progress = ego_progress

        # 4. Advance dynamic ghost (no-op when use_dynamic=False)
        if self.ghost_x is not None:
            self._advance_ghost()

        # 5. Sample ghost if needed (after cooldown, if any)
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
        elif self.ghost_x is None:
            own_available = bool(self.prev_lap_buffer)
            global_available = bool(self.use_global_pool and len(_global_lap_pool) > 0)
            if own_available or global_available:
                self._sample_ghost(ego_progress)

    def _sample_ghost(self, ego_progress: float):
        """Pick a point that is sufficiently ahead of ego.

        Source pool is selected probabilistically:
          - prob own_pool_weight: own prev_lap_buffer
          - prob (1 - own_pool_weight): global pool (cross-instance)
        Fall back to whichever is non-empty if the chosen pool is empty.
        """
        own_available = bool(self.prev_lap_buffer)
        global_available = bool(self.use_global_pool and len(_global_lap_pool) > 0)
        if not own_available and not global_available:
            return

        # Choose which pool to sample from this time
        use_own = (own_available
                   and (not global_available
                        or random.random() < self.own_pool_weight))

        if use_own:
            laps = [self.prev_lap_buffer]
        else:
            laps = list(_global_lap_pool)

        min_ahead_norm = self.min_ahead_m / max(self.track_length_m, 1.0)
        max_ahead_norm = self.max_ahead_m / max(self.track_length_m, 1.0)

        candidates = []  # list of (lap_ref, idx, px, py, pyaw, pprog, plat)
        for lap in laps:
            for idx, entry in enumerate(lap):
                # Backward compat: older laps may be 4-tuples (no lateral)
                if len(entry) >= 5:
                    px, py, pyaw, pprog, plat = entry[:5]
                else:
                    px, py, pyaw, pprog = entry[:4]
                    plat = 0.0
                rel = (pprog - ego_progress + 1.0) % 1.0
                if min_ahead_norm <= rel <= max_ahead_norm:
                    candidates.append((lap, idx, px, py, pyaw, pprog, plat))

        if not candidates:
            # No valid forward point in chosen pool → leave ghost inactive
            # this step. The lap-pool-mixing logic will retry next call.
            return
        pick = random.choice(candidates)
        lap_ref, idx, px, py, pyaw, pprog, plat = pick
        # Dynamic ghost: remember source lap + spawn index, pick velocity.
        self._active_lap_buffer = lap_ref
        self.ghost_buffer_index = float(idx)
        self.ghost_lifetime_steps = 0
        if self.use_dynamic:
            self.ghost_velocity_mps = random.uniform(
                float(self.velocity_min_mps), float(self.velocity_max_mps))
        else:
            self.ghost_velocity_mps = 0.0   # static
        # Random lateral offset perpendicular to ghost heading.
        # Pulls ghost OFF the prev-lap centerline so head-on collisions
        # are no longer the default geometry → ego (racing-line follower)
        # can pass without changing line.
        if self.lateral_offset_m > 0.0:
            off = random.uniform(-self.lateral_offset_m, self.lateral_offset_m)
            nx = -math.sin(pyaw)   # track-perpendicular unit vector at ghost yaw
            ny = math.cos(pyaw)
            px = px + off * nx
            py = py + off * ny
            plat = plat + off       # also reflect in stored Frenet D
        self.ghost_x, self.ghost_y, self.ghost_yaw = px, py, pyaw
        self.ghost_progress, self.ghost_lateral_offset = pprog, plat
        self.n_ghosts_sampled += 1

    def get_obs(self, ego_x: float, ego_y: float, ego_yaw: float,
                ego_progress: float = 0.0, ego_lateral_offset: float = 0.0,
                ego_speed_forward_mps: float = 0.0) -> List[float]:
        """8-dim ghost obs (Frenet + ego frame + lookahead + exists).

        See GHOST_OBS_DIM comment for the layout. All dims kept on a
        comparable scale (~[-2, +2]) for stable NN input.
        """
        if self.ghost_x is None:
            return [0.0] * GHOST_OBS_DIM

        # ── Frenet (track-aware) ──────────────────────────────────────
        # Track-along forward distance: positive = ghost ahead of ego
        long_diff = ((self.ghost_progress - ego_progress + 1.0) % 1.0) \
                    * self.track_length_m
        # Lateral diff (Frenet D) — ghost lateral - ego lateral, signed
        ph_lat = float(self.ghost_lateral_offset or 0.0)
        lateral_diff = ph_lat - float(ego_lateral_offset)

        # ── Ego-frame Cartesian helpers ──────────────────────────────
        dx = self.ghost_x - ego_x
        dy = self.ghost_y - ego_y
        cos_y = math.cos(ego_yaw)
        sin_y = math.sin(ego_yaw)
        rel_x = cos_y * dx + sin_y * dy
        rel_y = -sin_y * dx + cos_y * dy
        rel_yaw = ((self.ghost_yaw or 0.0) - ego_yaw + math.pi) \
                  % (2 * math.pi) - math.pi
        dist3d = math.hypot(dx, dy)

        # ── Lookahead (TTC) — closing speed = ego_v − ghost_v ─────────
        # Static ghost: closing speed = ego_v.
        # Dynamic ghost: ego_v − ghost_v (smaller closing rate → larger TTC).
        ghost_v = float(self.ghost_velocity_mps or 0.0)
        closing = max(float(ego_speed_forward_mps) - ghost_v, 1.0)
        ttc = long_diff / closing

        return [
            long_diff / 100.0,        # 0
            lateral_diff / 3.0,        # 1
            dist3d / 50.0,             # 2
            min(ttc / 3.0, 3.0),       # 3 (TTC normalized, ~1 at 3s)
            rel_x / 50.0,              # 4
            rel_y / 50.0,              # 5
            rel_yaw,                   # 6
            1.0,                       # 7 exists
        ]

    def step_reward(self, ego_x: float, ego_y: float, ego_yaw: float,
                    ego_progress: float, ego_speed_kmh: float,
                    w_collision: float, w_collision_kmh: float,
                    w_passing: float) -> Tuple[float, dict]:
        """Compute ghost-related reward for this step.

        ego_yaw is required when use_obb=True (rectangle overlap test).
        Collision penalty is first-touch only:
            penalty = w_collision + w_collision_kmh * ego_speed_kmh ** 2

        Returns:
            (reward_delta, info_dict)
        """
        if self.ghost_x is None:
            return 0.0, {}

        dx = self.ghost_x - ego_x
        dy = self.ghost_y - ego_y
        dist = math.hypot(dx, dy)
        info = {'ghost_dist': dist, 'ghost_progress': self.ghost_progress}
        delta = 0.0

        # Collision: OBB overlap (4.5m × 2m rectangles by default) or legacy circle
        if self.use_obb:
            collided = _obb_overlap(
                ego_x, ego_y, ego_yaw, self.car_length_m, self.car_width_m,
                self.ghost_x, self.ghost_y, self.ghost_yaw or 0.0,
                self.car_length_m, self.car_width_m)
        else:
            collided = dist < self.hit_radius_m
        # Every-frame overlap signal (drives the brake-override). Independent
        # of first-touch — if ego re-enters the OBB after braking out, this
        # fires again so the brake re-arms. Reward/count below stays
        # first-touch only so a single ghost cannot rack up unbounded
        # penalty.
        if collided:
            info['ghost_overlap'] = 1
        if collided and not self.collided_with_current:
            # First-touch only: count + reward fire once per ghost.
            # Penalty scales with ego kinetic energy (∝ kmh²) — analogous to
            # the existing wall/car-collision velocity weighting.
            penalty = w_collision + w_collision_kmh * (float(ego_speed_kmh) ** 2)
            delta -= penalty
            self.n_ghost_collisions += 1
            info['ghost_collision'] = 1
            info['ghost_collision_speed_kmh'] = float(ego_speed_kmh)
            info['ghost_collision_penalty'] = float(penalty)
            self.collided_with_current = True

        # Passing detection: ego_progress > ghost_progress + window (in normalized units)
        if self.ghost_progress is not None:
            rel = (ego_progress - self.ghost_progress + 1.0) % 1.0
            front_norm = self.pass_window_front_m / max(self.track_length_m, 1.0)
            # rel close to 0 = ghost and ego at same s; rel small = ego just ahead;
            # rel > front_norm = ego >40m ahead → passed
            # but we need exact "transition" not just "ahead"
            if rel >= front_norm and rel < 0.5:
                # Crossed forward of ghost — ghost respawns at a new location
                # next call (after cooldown) regardless of clean/dirty. Reward
                # only fires on clean pass; dirty pass gets info flag only.
                # The collision penalty is the deterrent (numerical + brake).
                if not self.collided_with_current:
                    delta += w_passing
                    self.n_ghost_passes += 1
                    info['ghost_pass'] = 1
                else:
                    info['ghost_pass_dirty'] = 1
                self._expire_ghost()

        return delta, info

    def stats(self) -> dict:
        return {
            'ghost_sampled': self.n_ghosts_sampled,
            'ghost_collisions': self.n_ghost_collisions,
            'ghost_passes': self.n_ghost_passes,
            'prev_lap_size': len(self.prev_lap_buffer),
            'current_lap_size': len(self.current_lap_buffer),
            'ghost_active': self.ghost_x is not None,
        }
