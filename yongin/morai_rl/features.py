"""GT Sophy paper-faithful feature vector builder for MORAI.

Feature groups (582 dims):
  A: Ego dynamics (12) — speed, accel, yaw_rate, slip, steer, accel, 4× tyre load
  B: Track-relative (7)
  C: 60-point 3D lookahead, speed-proportional spacing (540)
  D: Context (2)
  E: Flags — off-course, wall contact (2)

Normalization: z-score from uniform distribution ranges (paper method).
Reference: Wurman et al., Nature 602, 223-228 (2022)
"""

import math
import numpy as np

from morai_rl.tyre_load import TyreLoadEstimator

LOOKAHEAD_N_POINTS = 60
LOOKAHEAD_3RAIL_DIMS = LOOKAHEAD_N_POINTS * 3 * 3
LOOKAHEAD_5RAIL_DIMS = LOOKAHEAD_N_POINTS * 5 * 3

OBS_DIM = 582  # 31 (proprio) + 7 (track) + 540 (lookahead) + 2 (context) + 2 (flags)
OBS_DIM_LOOKAHEAD5 = (
    OBS_DIM + (LOOKAHEAD_5RAIL_DIMS - LOOKAHEAD_3RAIL_DIMS)
)  # 942 = 31 + 7 + 900 + 2 + 2
OBS_SCHEMA_VERSION = 2  # bump when feature layout changes; v2 = obs-bug-fix (yaw_rate/signed_offset/vel_x corrected, 2026-05-03)

# ── Tire/slip dims (Group A4) — privileged-state for asymmetric critic ──
# Indices in the 582-dim ego proprio that carry tire/slip information:
#   9      : body slip_angle (rad) — atan2(vy, vx), deploy-portable
#   10..13 : tyre_load FL/FR/RL/RR (Newtons; computed from ax/ay locally, deploy-portable)
#   14..17 : per-tire slip_angle FL/FR/RL/RR (rad) — wheel sensor only, sim-only
#   18..21 : per-tire slip_ratio FL/FR/RL/RR — wheel sensor only, sim-only
# Asymmetric: only the per-tire (14..21) stays critic-only; body slip + tyre_load
# return to actor since both are reproducible at deploy from base VehicleInfo.
TIRE_OBS_INDICES = [
    14, 15, 16, 17,  # slip_angle FL/FR/RL/RR
    18, 19, 20, 21,  # slip_ratio FL/FR/RL/RR
]
NON_TIRE_OBS_INDICES = [i for i in range(OBS_DIM) if i not in set(TIRE_OBS_INDICES)]
ACTOR_OBS_DIM_NO_TIRE = OBS_DIM - len(TIRE_OBS_INDICES)  # 574
NON_TIRE_OBS_INDICES_LOOKAHEAD5 = [
    i for i in range(OBS_DIM_LOOKAHEAD5) if i not in set(TIRE_OBS_INDICES)
]
ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5 = (
    OBS_DIM_LOOKAHEAD5 - len(TIRE_OBS_INDICES)
)  # 934

# ── Multi-car opponent observation constants ─────────────────────────
N_OPPONENTS = 9          # max opponents to observe (future-proof for 10 cars)
OPP_DIMS_PER = 9         # rel_pos(3) + rel_vel(3) + rel_accel(3)
N_OPP_TOTAL = N_OPPONENTS * OPP_DIMS_PER  # 81
N_CONTACT = 1            # car_contact boolean
MULTICAR_OBS_DIM = OBS_DIM + N_OPP_TOTAL + N_CONTACT  # 655

# ── 4-car phase1 multicar observation constants ──────────────────────
MC4_PHASE1_N_OPPONENTS = 3
MC4_PHASE1_OPP_DIMS_PER = 10
MC4_PHASE1_GLOBAL_DIMS = 6
MC4_PHASE1_TOTAL_DIMS = MC4_PHASE1_N_OPPONENTS * MC4_PHASE1_OPP_DIMS_PER
MC4_PHASE1_OBS_DIM = OBS_DIM + MC4_PHASE1_TOTAL_DIMS + MC4_PHASE1_GLOBAL_DIMS  # 609

# ── 7-car phase1 multicar observation constants ──────────────────────
MC7_PHASE1_N_OPPONENTS = 6
MC7_PHASE1_OPP_DIMS_PER = 10
MC7_PHASE1_GLOBAL_DIMS = 6
MC7_PHASE1_TOTAL_DIMS = MC7_PHASE1_N_OPPONENTS * MC7_PHASE1_OPP_DIMS_PER
MC7_PHASE1_OBS_DIM = OBS_DIM + MC7_PHASE1_TOTAL_DIMS + MC7_PHASE1_GLOBAL_DIMS  # 639

# ── 7-car direct-interaction observation constants ───────────────────
MC7_DIRECT_N_OPPONENTS = 6
MC7_DIRECT_OPP_DIMS_PER = 11
MC7_DIRECT_GLOBAL_DIMS = 6
MC7_DIRECT_TOTAL_DIMS = MC7_DIRECT_N_OPPONENTS * MC7_DIRECT_OPP_DIMS_PER
MC7_DIRECT_OBS_DIM = OBS_DIM + MC7_DIRECT_TOTAL_DIMS + MC7_DIRECT_GLOBAL_DIMS  # 645

# ── 7-car direct-interaction+accel observation constants ─────────────
MC7_DIRECT657_N_OPPONENTS = 6
MC7_DIRECT657_OPP_DIMS_PER = 13
MC7_DIRECT657_GLOBAL_DIMS = 6
MC7_DIRECT657_TOTAL_DIMS = MC7_DIRECT657_N_OPPONENTS * MC7_DIRECT657_OPP_DIMS_PER
MC7_DIRECT657_OBS_DIM = (
    OBS_DIM + MC7_DIRECT657_TOTAL_DIMS + MC7_DIRECT657_GLOBAL_DIMS
)  # 657

# ── 7-car direct-interaction+temporal observation constants ──────────
MC7_DIRECT675_N_OPPONENTS = 6
MC7_DIRECT675_OPP_DIMS_PER = 15
MC7_DIRECT675_GLOBAL_DIMS = 6
MC7_DIRECT675_EGO_HISTORY_DIMS = 6
MC7_DIRECT675_TOTAL_DIMS = MC7_DIRECT675_N_OPPONENTS * MC7_DIRECT675_OPP_DIMS_PER
MC7_DIRECT675_OBS_DIM = (
    OBS_DIM + MC7_DIRECT675_TOTAL_DIMS + MC7_DIRECT675_GLOBAL_DIMS +
    MC7_DIRECT675_EGO_HISTORY_DIMS
)  # 675

# ── Free-space + Frenet kinematics observation constants ─────────────
FREESPACE_N_LOOKAHEAD = 60
FREESPACE_DIMS_PER_POINT = 2   # free_left, free_right
FREESPACE_LOOKAHEAD_DIMS = FREESPACE_N_LOOKAHEAD * FREESPACE_DIMS_PER_POINT  # 120
FREESPACE_FRENET_DIMS = 10     # 5 × 2 (front + rear nearest opponent)
FREESPACE_TOTAL_TAIL = FREESPACE_LOOKAHEAD_DIMS + FREESPACE_FRENET_DIMS  # 130
FREESPACE_OBS_DIM = OBS_DIM + FREESPACE_TOTAL_TAIL  # 703
FREESPACE_CAR_HALF_W = 0.9    # ~1.8m car width / 2
FREESPACE_CAR_HALF_L = 2.25   # ~4.5m car length / 2

# ── Multi-ghost 1vN observation constants (paper-aligned) ────────────
# 14 slots (7 ahead + 7 behind) sorted by abs(long_diff). Per-slot 9 dim:
#   0  long_diff      Frenet S, signed (+ ahead / - behind)
#   1  lateral_diff   Frenet D (ghost_lat - ego_lat)
#   2  rel_v_long     ego_v_s - ghost_v_s  (closing speed along track)
#   3  rel_v_lat      ghost_v_d - ego_v_d  (relative lateral motion)
#   4  rel_x          ego frame forward (Cartesian)
#   5  rel_y          ego frame lateral (Cartesian)
#   6  ttc            long_diff / max(rel_v_long, eps), capped at 10
#   7  rel_yaw        ghost_yaw - ego_yaw, wrapped to [-π, π]
#   8  exists         0/1
MULTIGHOST_N_SLOTS_AHEAD = 7
MULTIGHOST_N_SLOTS_BEHIND = 7
MULTIGHOST_N_SLOTS = MULTIGHOST_N_SLOTS_AHEAD + MULTIGHOST_N_SLOTS_BEHIND  # 14
MULTIGHOST_DIMS_PER_SLOT = 9
MULTIGHOST_OBS_DIM = MULTIGHOST_N_SLOTS * MULTIGHOST_DIMS_PER_SLOT  # 126
MULTIGHOST_RADIUS_M = 500.0    # per-slot ghost obs radius window

# 1vN multi-ghost full obs (critic side): ego 582 + ghost 126 = 708
MULTIGHOST_FULL_OBS_DIM = OBS_DIM + MULTIGHOST_OBS_DIM           # 708
# Actor side: ego (no per-tire-slip) + ghost 126
MULTIGHOST_ACTOR_OBS_DIM = ACTOR_OBS_DIM_NO_TIRE + MULTIGHOST_OBS_DIM  # 700
MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5 = (
    OBS_DIM_LOOKAHEAD5 + MULTIGHOST_OBS_DIM
)  # 1068
MULTIGHOST_ACTOR_OBS_DIM_LOOKAHEAD5 = (
    ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5 + MULTIGHOST_OBS_DIM
)  # 1060

# Single-active-ghost variant using the same per-slot 9-dim layout as
# MultiGhostState, but only exposing one selected slot to the policy.
SINGLE_GHOST_SLOT_OBS_DIM = MULTIGHOST_DIMS_PER_SLOT  # 9
SINGLE_GHOST_FULL_OBS_DIM = OBS_DIM + SINGLE_GHOST_SLOT_OBS_DIM  # 591
SINGLE_GHOST_ACTOR_OBS_DIM = (
    ACTOR_OBS_DIM_NO_TIRE + SINGLE_GHOST_SLOT_OBS_DIM
)  # 583
SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5 = (
    OBS_DIM_LOOKAHEAD5 + SINGLE_GHOST_SLOT_OBS_DIM
)  # 951
SINGLE_GHOST_ACTOR_OBS_DIM_LOOKAHEAD5 = (
    ACTOR_OBS_DIM_NO_TIRE_LOOKAHEAD5 + SINGLE_GHOST_SLOT_OBS_DIM
)  # 943

# Per-slot dim group indices (for domain-randomization mask).
# - velocity (vision-derived poorly): mask often
# - frenet (vision-derived poorly without map fusion): mask often
# - cartesian (vision-derived OK from BBoxes + depth): mask rarely
# - meta: ttc derivable; rel_yaw vision-derived OK; exists NEVER mask
MULTIGHOST_SLOT_DIM_GROUPS = {
    'frenet':    [0, 1],
    'velocity':  [2, 3],
    'cartesian': [4, 5],
    'ttc':       [6],
    'rel_yaw':   [7],
    # exists (idx 8) intentionally absent — never mask
}
MULTIGHOST_DEFAULT_MASK_WEIGHTS = {
    'frenet':    0.4,
    'velocity':  0.5,
    'cartesian': 0.1,
    'ttc':       0.2,
    'rel_yaw':   0.1,
}


def apply_multighost_obs_dim_mask(
        ghost_obs: np.ndarray,
        mask_prob: float,
        mask_weights: dict | None = None,
        rng: np.random.Generator | None = None) -> np.ndarray:
    """Per-slot random mask (zero-out) for vision-robustness training.

    For each slot independently, with prob `mask_prob` enter mask mode. Then
    for each dim group, with prob = group's weight, zero its dims out.
    `exists` (idx 8) is NEVER masked (slot occupancy stays valid signal).

    Args:
        ghost_obs: (N_SLOTS * DIMS_PER_SLOT,) flat array (in-slot order).
        mask_prob: per-slot probability of activating mask mode.
        mask_weights: per-group dropout prob inside masked slot. Defaults to
            MULTIGHOST_DEFAULT_MASK_WEIGHTS.
        rng: numpy Generator (default: np.random.default_rng()).

    Returns:
        New array with selected dims zeroed (does not modify input).
    """
    if mask_prob <= 0.0:
        return ghost_obs
    if rng is None:
        rng = np.random.default_rng()
    weights = mask_weights if mask_weights is not None else MULTIGHOST_DEFAULT_MASK_WEIGHTS
    out = ghost_obs.copy()
    for s in range(MULTIGHOST_N_SLOTS):
        if rng.random() >= mask_prob:
            continue
        slot_off = s * MULTIGHOST_DIMS_PER_SLOT
        for group, dims in MULTIGHOST_SLOT_DIM_GROUPS.items():
            w = float(weights.get(group, 0.0))
            if w <= 0.0:
                continue
            if rng.random() < w:
                for d in dims:
                    out[slot_off + d] = 0.0
    return out


def collapse_multighost_obs_to_single_slot(ghost_obs: np.ndarray) -> np.ndarray:
    """Return the nearest active 9-dim slot from a 14-slot ghost observation.

    The single-ghost training shape keeps the same slot layout as the 1vN
    feature but drops the unused 13 slots. Empty observations return zeros.
    """
    slots = np.asarray(
        ghost_obs, dtype=np.float32).reshape(
            MULTIGHOST_N_SLOTS, MULTIGHOST_DIMS_PER_SLOT)
    exists = slots[:, 8] > 0.0
    out = np.zeros(SINGLE_GHOST_SLOT_OBS_DIM, dtype=np.float32)
    if not np.any(exists):
        return out
    active_indices = np.flatnonzero(exists)
    nearest = active_indices[np.argmin(np.abs(slots[active_indices, 0]))]
    out[:] = slots[nearest]
    return out

# ── Z-score parameters (uniform distribution) ──────────────────────
# For U(a,b): mean = (a+b)/2, std = (b-a)/sqrt(12)

_SQRT12 = math.sqrt(12)

# Group A: Proprioceptive (31) — paper-aligned order
_RANGES_A = [
    # A1: v_t linear velocity (3)
    (0, 70),                          # forward_speed (m/s, 0-252 km/h)
    (-15, 15),                        # lateral_speed (m/s)
    (-15, 15),                        # vertical_speed (m/s)
    # A2: v̇_t linear acceleration (3)
    (-15, 15),                        # lon_accel (m/s²)
    (-15, 15),                        # lat_accel (m/s²)
    (-15, 15),                        # vertical_accel (m/s²)
    # A3: v^r_t angular velocity (3)
    (-90, 90),                        # yaw_rate (deg/s)
    (-90, 90),                        # roll_rate (deg/s)
    (-90, 90),                        # pitch_rate (deg/s)
    # A4: tyre/slip (13)
    (-math.pi / 4, math.pi / 4),     # slip_angle (rad, body)
    (0, 3000.0),                      # tyre_load_FL (Newtons)
    (0, 3000.0),                      # tyre_load_FR
    (0, 3000.0),                      # tyre_load_RL
    (0, 3000.0),                      # tyre_load_RR
    (-math.pi, math.pi),             # slip_angle_FL (rad, per-tyre)
    (-math.pi, math.pi),             # slip_angle_FR
    (-math.pi, math.pi),             # slip_angle_RL
    (-math.pi, math.pi),             # slip_angle_RR
    (-1.5, 1.5),                     # slip_ratio_FL
    (-1.5, 1.5),                     # slip_ratio_FR
    (-1.5, 1.5),                     # slip_ratio_RL
    (-1.5, 1.5),                     # slip_ratio_RR
    # A5: u_t current input (3)
    (0, 1),                           # throttle
    (0, 1),                           # brake
    (-1, 1),                          # steering
    # A6: s_t steering history (3) — last 3 steps absolute steering
    (-1, 1),
    (-1, 1),
    (-1, 1),
    # A7: d_t steer delta history (3)
    (-1, 1),
    (-1, 1),
    (-1, 1),
]

# Group B: Track-relative (7)
_RANGES_B = [
    (-1, 1),    # lat_offset / half_width
    (-1, 1),    # sin(heading_error)
    (-1, 1),    # cos(heading_error)
    (0, 1),     # dist_left / half_width
    (0, 1),     # dist_right / half_width
    (-1, 1),    # sin(2π × progress)
    (-1, 1),    # cos(2π × progress)
]

# Group C: 3D Lookahead ego-relative coords (540 = 60 × 3 lines × 3 coords)
_RANGE_C = (-500, 500)  # meters

# Group D: Context (2)
_RANGES_D = [(0, 1), (0, 1)]

# Group E: Flags (2)
_RANGES_E = [(0, 1), (0, 1)]

_N_A = len(_RANGES_A)
_N_B = len(_RANGES_B)
_N_C = LOOKAHEAD_3RAIL_DIMS
_N_C_LOOKAHEAD5 = LOOKAHEAD_5RAIL_DIMS
_N_D = len(_RANGES_D)
_N_E = len(_RANGES_E)

# Group F: Opponent features — per-opponent (min, max)
_RANGES_OPP_PER = [
    (-500, 500),   # rel_pos_x (ego frame, meters)
    (-500, 500),   # rel_pos_y
    (-50, 50),     # rel_pos_z
    (-100, 100),   # rel_vel_x (ego frame, m/s)
    (-100, 100),   # rel_vel_y
    (-30, 30),     # rel_vel_z
    (-30, 30),     # rel_accel_x (ego frame, m/s²)
    (-30, 30),     # rel_accel_y
    (-30, 30),     # rel_accel_z
]
_RANGES_CONTACT = [(-1, 1)]  # symmetric so absent (0) → z-score 0, not -1.73

_RANGES_MC4_OPP_PER = [
    (-80.0, 80.0),     # rel_x_m
    (-20.0, 20.0),     # rel_y_m
    (-30.0, 30.0),     # rel_vx_mps
    (-15.0, 15.0),     # rel_vy_mps
    (-150.0, 150.0),   # track_gap_m
    (-1.0, 1.0),       # heading_diff_sin
    (-1.0, 1.0),       # heading_diff_cos
    (0.0, 10.0),       # ttc_s
    (-1.0, 1.0),       # lateral_overlap
    (-1.0, 1.0),       # is_present
]
_RANGES_MC7_DIRECT_OPP_PER = [
    (-80.0, 80.0),     # rel_x_m
    (-20.0, 20.0),     # rel_y_m
    (0.0, 100.0),      # distance_m
    (-30.0, 30.0),     # rel_vx_mps
    (-15.0, 15.0),     # rel_vy_mps
    (-150.0, 150.0),   # track_gap_m
    (-1.0, 1.0),       # heading_diff_sin
    (-1.0, 1.0),       # heading_diff_cos
    (0.0, 10.0),       # ttc_s
    (-1.0, 1.0),       # lateral_overlap
    (-1.0, 1.0),       # is_present
]
_RANGES_MC7_DIRECT657_OPP_PER = [
    (-80.0, 80.0),     # rel_x_m
    (-20.0, 20.0),     # rel_y_m
    (0.0, 100.0),      # distance_m
    (-30.0, 30.0),     # rel_vx_mps
    (-15.0, 15.0),     # rel_vy_mps
    (-30.0, 30.0),     # rel_ax_mps2
    (-30.0, 30.0),     # rel_ay_mps2
    (-150.0, 150.0),   # track_gap_m
    (-1.0, 1.0),       # heading_diff_sin
    (-1.0, 1.0),       # heading_diff_cos
    (0.0, 10.0),       # ttc_s
    (-1.0, 1.0),       # lateral_overlap
    (-1.0, 1.0),       # is_present
]
_RANGES_MC7_DIRECT675_OPP_PER = [
    (-80.0, 80.0),     # rel_x_m
    (-20.0, 20.0),     # rel_y_m
    (0.0, 100.0),      # distance_m
    (-30.0, 30.0),     # rel_vx_mps
    (-15.0, 15.0),     # rel_vy_mps
    (-30.0, 30.0),     # rel_ax_mps2
    (-30.0, 30.0),     # rel_ay_mps2
    (-150.0, 150.0),   # track_gap_m
    (-1.0, 1.0),       # heading_diff_sin
    (-1.0, 1.0),       # heading_diff_cos
    (0.0, 10.0),       # ttc_s
    (-1.0, 1.0),       # lateral_overlap
    (-1.0, 1.0),       # is_present
    (-180.0, 180.0),   # rel_yaw_rate_dps
    (-15.0, 15.0),     # opp_longitudinal_accel_mps2
]
_RANGES_MC4_GLOBAL = [
    (0.0, 150.0),      # nearest_front_gap_m
    (0.0, 150.0),      # nearest_rear_gap_m
    (0.0, 30.0),       # front_closing_speed_mps
    (0.0, 30.0),       # rear_closing_speed_mps
    (-1.0, 1.0),       # left_occupied
    (-1.0, 1.0),       # right_occupied
]
_RANGES_MC7_DIRECT675_EGO_HISTORY = [
    (-1.0, 1.0),       # prev_steer_delta_1
    (-1.0, 1.0),       # prev_steer_delta_2
    (-1.0, 1.0),       # prev_steer_delta_3
    (-1.0, 1.0),       # prev_accel_1
    (-1.0, 1.0),       # prev_accel_2
    (-1.0, 1.0),       # prev_accel_3
]


def _build_zscore_params(obs_dim=OBS_DIM, lookahead_dims=_N_C):
    """Precompute mean/std arrays for z-score normalization."""
    means = np.zeros(obs_dim, dtype=np.float32)
    stds = np.ones(obs_dim, dtype=np.float32)
    idx = 0
    for lo, hi in _RANGES_A:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    for lo, hi in _RANGES_B:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    m_c = (_RANGE_C[0] + _RANGE_C[1]) / 2.0
    s_c = (_RANGE_C[1] - _RANGE_C[0]) / _SQRT12
    means[idx:idx + lookahead_dims] = m_c
    stds[idx:idx + lookahead_dims] = s_c
    idx += lookahead_dims
    for lo, hi in _RANGES_D + _RANGES_E:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


ZSCORE_MEAN, ZSCORE_STD = _build_zscore_params()
ZSCORE_MEAN_LOOKAHEAD5, ZSCORE_STD_LOOKAHEAD5 = _build_zscore_params(
    OBS_DIM_LOOKAHEAD5, _N_C_LOOKAHEAD5)


def _build_opp_zscore_params():
    """Precompute mean/std for opponent features (82 dims)."""
    n = N_OPP_TOTAL + N_CONTACT
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(N_OPPONENTS):
        for lo, hi in _RANGES_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_CONTACT:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


OPP_ZSCORE_MEAN, OPP_ZSCORE_STD = _build_opp_zscore_params()


def _build_mc4_phase1_zscore_params():
    """Precompute mean/std for 4-car phase1 multicar tail (36 dims)."""
    n = MC4_PHASE1_TOTAL_DIMS + MC4_PHASE1_GLOBAL_DIMS
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(MC4_PHASE1_N_OPPONENTS):
        for lo, hi in _RANGES_MC4_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_MC4_GLOBAL:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


MC4_PHASE1_ZSCORE_MEAN, MC4_PHASE1_ZSCORE_STD = _build_mc4_phase1_zscore_params()


def _build_mc7_phase1_zscore_params():
    """Precompute mean/std for 7-car phase1 multicar tail (66 dims)."""
    n = MC7_PHASE1_TOTAL_DIMS + MC7_PHASE1_GLOBAL_DIMS
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(MC7_PHASE1_N_OPPONENTS):
        for lo, hi in _RANGES_MC4_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_MC4_GLOBAL:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


MC7_PHASE1_ZSCORE_MEAN, MC7_PHASE1_ZSCORE_STD = _build_mc7_phase1_zscore_params()


def _build_mc7_direct_zscore_params():
    """Precompute mean/std for 7-car direct-interaction multicar tail (72 dims)."""
    n = MC7_DIRECT_TOTAL_DIMS + MC7_DIRECT_GLOBAL_DIMS
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(MC7_DIRECT_N_OPPONENTS):
        for lo, hi in _RANGES_MC7_DIRECT_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_MC4_GLOBAL:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


MC7_DIRECT_ZSCORE_MEAN, MC7_DIRECT_ZSCORE_STD = _build_mc7_direct_zscore_params()


def _build_mc7_direct657_zscore_params():
    """Precompute mean/std for 7-car direct+accel multicar tail (84 dims)."""
    n = MC7_DIRECT657_TOTAL_DIMS + MC7_DIRECT657_GLOBAL_DIMS
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(MC7_DIRECT657_N_OPPONENTS):
        for lo, hi in _RANGES_MC7_DIRECT657_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_MC4_GLOBAL:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


MC7_DIRECT657_ZSCORE_MEAN, MC7_DIRECT657_ZSCORE_STD = _build_mc7_direct657_zscore_params()


def _build_mc7_direct675_zscore_params():
    """Precompute mean/std for 7-car temporal direct-interaction tail (102 dims)."""
    n = (MC7_DIRECT675_TOTAL_DIMS + MC7_DIRECT675_GLOBAL_DIMS +
         MC7_DIRECT675_EGO_HISTORY_DIMS)
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(MC7_DIRECT675_N_OPPONENTS):
        for lo, hi in _RANGES_MC7_DIRECT675_OPP_PER:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for lo, hi in _RANGES_MC4_GLOBAL:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    for lo, hi in _RANGES_MC7_DIRECT675_EGO_HISTORY:
        means[idx] = (lo + hi) / 2.0
        stds[idx] = (hi - lo) / _SQRT12
        idx += 1
    return means, stds


MC7_DIRECT675_ZSCORE_MEAN, MC7_DIRECT675_ZSCORE_STD = _build_mc7_direct675_zscore_params()


# ── Free-space + Frenet z-score ranges ──────────────────────────────
_RANGES_FREESPACE_PER_POINT = [
    (0.0, 10.0),       # free_left (meters)
    (0.0, 10.0),       # free_right (meters)
]
_RANGES_FRENET_PER_OPP = [
    (-150.0, 150.0),   # delta_s — track longitudinal distance (m)
    (-10.0, 10.0),     # delta_d — track lateral distance (m)
    (-30.0, 30.0),     # delta_v_s — longitudinal relative speed (m/s)
    (-10.0, 10.0),     # delta_v_d — lateral relative speed (m/s)
    (0.0, 10.0),       # ttc — time to collision (s)
]


def _build_freespace_zscore_params():
    """Precompute mean/std for free-space tail (130 dims)."""
    n = FREESPACE_TOTAL_TAIL
    means = np.zeros(n, dtype=np.float32)
    stds = np.ones(n, dtype=np.float32)
    idx = 0
    for _ in range(FREESPACE_N_LOOKAHEAD):
        for lo, hi in _RANGES_FREESPACE_PER_POINT:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    for _ in range(2):  # front + rear
        for lo, hi in _RANGES_FRENET_PER_OPP:
            means[idx] = (lo + hi) / 2.0
            stds[idx] = (hi - lo) / _SQRT12
            idx += 1
    return means, stds


FREESPACE_ZSCORE_MEAN, FREESPACE_ZSCORE_STD = _build_freespace_zscore_params()


def _wrap_to_half(delta, length):
    """Wrap delta to [-length/2, length/2]."""
    half = length * 0.5
    while delta > half:
        delta -= length
    while delta < -half:
        delta += length
    return delta


def _wrap_to_pi(angle_rad):
    """Wrap angle to [-pi, pi]."""
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


_tyre_estimator = TyreLoadEstimator()


class FeatureBuilder:
    """Builds z-score normalized feature vector from MORAI state."""

    LOOKAHEAD_Z_REPAIR_THRESHOLD_M = 20.0

    def __init__(self, track_geometry):
        self._geo = track_geometry
        self._dt = 1.0 / 60.0
        self._steer_abs_history = [0.0, 0.0, 0.0]   # s_t: last 3 absolute steers
        self._steer_delta_history = [0.0, 0.0, 0.0]  # d_t: last 3 steer deltas
        self._last_steer = 0.0
        self._lookahead_z_offset = 0.0
        self._lookahead_z_offset_calibrated = False

    def reset(self, dt=1.0 / 60.0):
        """Reset per-episode state."""
        self._dt = dt
        self._steer_abs_history = [0.0, 0.0, 0.0]
        self._steer_delta_history = [0.0, 0.0, 0.0]
        self._last_steer = 0.0
        self._lookahead_z_offset = 0.0
        self._lookahead_z_offset_calibrated = False

    def _nearest_route_z(self, x, y):
        point_in_pitin = getattr(self._geo, '_point_in_pitin_route', None)
        if callable(point_in_pitin):
            try:
                if point_in_pitin(x, y):
                    tree = getattr(self._geo, '_pitin_centerline_tree', None)
                    pts3d = getattr(self._geo, '_pitin_centerline_3d', None)
                    if tree is not None and pts3d is not None and len(pts3d) > 0:
                        _, idx = tree.query([x, y])
                        return float(pts3d[int(idx), 2])
            except Exception:
                pass

        tree = getattr(self._geo, '_lookahead_centerline_tree', None)
        pts3d = getattr(self._geo, '_lookahead_centerline_3d', None)
        if tree is None or pts3d is None or len(pts3d) == 0:
            tree = getattr(self._geo, '_centerline_tree', None)
            pts3d = getattr(self._geo, '_centerline_3d', None)
        if tree is None or pts3d is None or len(pts3d) == 0:
            return None

        try:
            _, idx = tree.query([x, y])
            return float(pts3d[int(idx), 2])
        except Exception:
            return None

    def _lookahead_vehicle_z(self, x, y, raw_z):
        try:
            z = float(raw_z)
        except (TypeError, ValueError):
            z = 0.0

        route_z = self._nearest_route_z(x, y)
        if route_z is None:
            return z
        if not math.isfinite(z):
            self._lookahead_z_offset = 0.0
            self._lookahead_z_offset_calibrated = False
            return route_z

        corrected_z = z + self._lookahead_z_offset
        residual = corrected_z - route_z

        # Some variable/competition paths report chassis location.z with a
        # different vertical origin while x/y/yaw remain in map coordinates.
        # Calibrate that origin offset instead of keying on a specific FPS or
        # mode, so normal world-z VehicleInfo stays unchanged.
        if ((not self._lookahead_z_offset_calibrated)
                or abs(residual) > self.LOOKAHEAD_Z_REPAIR_THRESHOLD_M):
            raw_residual = z - route_z
            self._lookahead_z_offset = (
                route_z - z
                if abs(raw_residual) > self.LOOKAHEAD_Z_REPAIR_THRESHOLD_M
                else 0.0
            )
            self._lookahead_z_offset_calibrated = True
            corrected_z = z + self._lookahead_z_offset

        return corrected_z

    def _z_with_lookahead_offset(self, raw_z):
        try:
            z = float(raw_z)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(z):
            return 0.0
        return z + self._lookahead_z_offset

    def build(self, vinfo, progress, step_count, max_steps,
              prev_steer=0.0, prev_accel=0.0,
              is_off_course=False, is_wall_contact=False,
              lookahead5=False):
        """Build the base ego feature vector.

        Args:
            vinfo: dict with x, y, z, rot_z, vx, vy, vz, accel_x, accel_y,
                   yaw_rate, slip_angle
            progress: track progress [0, 1]
            step_count, max_steps: episode timing
            prev_steer, prev_accel: previous actions [-1, 1]
            is_off_course: outside drivable area
            is_wall_contact: within wall contact threshold

        Returns:
            np.ndarray shape (582,) or (942,) dtype float32
        """
        x = vinfo['x']
        y = vinfo['y']
        z = self._lookahead_vehicle_z(x, y, vinfo.get('z', 0.0))
        yaw_deg = vinfo['rot_z']

        # VehicleInfo vx/vy are already in local (ego) frame
        forward_speed = vinfo['vx']
        lateral_speed = vinfo['vy']

        # VehicleInfo accel_x/accel_y are already in local (ego) frame
        lon_accel = vinfo['accel_x']
        lat_accel = vinfo['accel_y']

        # MORAI sim sends ang_v* in deg/s for all axes (consistent with roll/
        # pitch which were never converted). Previous commit 3ef43950 wrongly
        # applied math.degrees() here, causing ×57.3 over-conversion — raw
        # yaw_rate std ~5000 deg/s instead of ~89, fully saturating obs[6].
        yaw_rate = vinfo.get('ang_vz', 0.0)
        roll_rate = vinfo.get('ang_vx', 0.0)
        pitch_rate = vinfo.get('ang_vy', 0.0)

        # Slip angle (from VehicleInfo if available, else compute)
        slip_angle = vinfo.get('slip_angle', 0.0)
        if slip_angle == 0.0 and abs(forward_speed) > 1.0:
            slip_angle = math.atan2(lateral_speed, abs(forward_speed))

        # Tyre load estimation (4 wheels: FL, FR, RL, RR)
        tyre_loads = _tyre_estimator.estimate(lon_accel, lat_accel)

        # Per-tyre slip (from wheel template, 0 if unavailable)
        sa_fl = vinfo.get('slip_angle_fl', 0.0)
        sa_fr = vinfo.get('slip_angle_fr', 0.0)
        sa_rl = vinfo.get('slip_angle_rl', 0.0)
        sa_rr = vinfo.get('slip_angle_rr', 0.0)
        sr_fl = vinfo.get('slip_ratio_fl', 0.0)
        sr_fr = vinfo.get('slip_ratio_fr', 0.0)
        sr_rl = vinfo.get('slip_ratio_rl', 0.0)
        sr_rr = vinfo.get('slip_ratio_rr', 0.0)

        # A1: v_t linear velocity (3)
        vertical_speed = vinfo.get('vz', 0.0)
        # A2: v̇_t linear accel (3)
        vertical_accel = vinfo.get('accel_z', 0.0)

        # u_t: current input (derive from prev_accel)
        if prev_accel >= 0:
            u_throttle = max(0.1, float(prev_accel))
            u_brake = 0.0
        else:
            u_throttle = 0.0
            u_brake = float(-prev_accel)
        u_steering = float(prev_steer)

        # Update history buffers
        steer_delta = u_steering - self._last_steer
        self._steer_abs_history.append(u_steering)
        self._steer_abs_history = self._steer_abs_history[-3:]
        self._steer_delta_history.append(steer_delta)
        self._steer_delta_history = self._steer_delta_history[-3:]
        self._last_steer = u_steering

        # Group A: Proprioceptive (31)
        a = [
            # A1: v_t (3)
            forward_speed, lateral_speed, vertical_speed,
            # A2: v̇_t (3)
            lon_accel, lat_accel, vertical_accel,
            # A3: v^r_t (3)
            yaw_rate, roll_rate, pitch_rate,
            # A4: tyre/slip (13)
            slip_angle,
            tyre_loads[0], tyre_loads[1], tyre_loads[2], tyre_loads[3],
            sa_fl, sa_fr, sa_rl, sa_rr,
            sr_fl, sr_fr, sr_rl, sr_rr,
            # A5: u_t (3)
            u_throttle, u_brake, u_steering,
            # A6: s_t steering history (3)
            self._steer_abs_history[0], self._steer_abs_history[1], self._steer_abs_history[2],
            # A7: d_t delta history (3)
            self._steer_delta_history[0], self._steer_delta_history[1], self._steer_delta_history[2],
        ]

        # Group B: Track-relative (7)
        local_hw = self._geo.get_local_half_width(x, y)
        lat_offset = self._geo.get_signed_lateral_offset(x, y)
        heading_err = self._geo.get_heading_error(x, y, yaw_deg)
        dist_left, dist_right = self._geo.get_wall_distances(x, y)

        b = [lat_offset / local_hw if local_hw > 0 else 0.0,
             math.sin(heading_err),
             math.cos(heading_err),
             dist_left / local_hw if local_hw > 0 else 0.5,
             dist_right / local_hw if local_hw > 0 else 0.5,
             math.sin(2.0 * math.pi * progress),
             math.cos(2.0 * math.pi * progress)]

        # Group C: 60-point 3D lookahead.
        speed_ms = max(forward_speed, 0.0)
        if lookahead5:
            c = self._geo.get_track_lookahead_60_5rail_3d(
                x, y, z, yaw_deg, speed_ms=speed_ms)
            obs_dim = OBS_DIM_LOOKAHEAD5
            n_c = _N_C_LOOKAHEAD5
            zscore_mean = ZSCORE_MEAN_LOOKAHEAD5
            zscore_std = ZSCORE_STD_LOOKAHEAD5
        else:
            c = self._geo.get_track_lookahead_60_3d(
                x, y, z, yaw_deg, speed_ms=speed_ms)
            obs_dim = OBS_DIM
            n_c = _N_C
            zscore_mean = ZSCORE_MEAN
            zscore_std = ZSCORE_STD

        # Group D: Context (2)
        step_ratio = 0.0
        if max_steps and max_steps > 0:
            step_ratio = float(step_count) / float(max_steps)
        d = [step_ratio, float(np.clip(progress, 0.0, 1.0))]

        # Group E: Flags (2)
        e = [1.0 if is_off_course else 0.0,
             1.0 if is_wall_contact else 0.0]

        # Assemble raw features
        features = np.empty(obs_dim, dtype=np.float32)
        off = 0
        features[off:off + _N_A] = a; off += _N_A
        features[off:off + _N_B] = b; off += _N_B
        features[off:off + n_c] = c; off += n_c
        features[off:off + _N_D] = d; off += _N_D
        features[off:off + _N_E] = e

        # Z-score normalization
        features = (features - zscore_mean) / zscore_std

        # Safety: NaN/Inf → 0
        features = np.nan_to_num(features, nan=0.0, posinf=5.0, neginf=-5.0)

        return features

    def build_lookahead5(self, vinfo, progress, step_count, max_steps,
                         prev_steer=0.0, prev_accel=0.0,
                         is_off_course=False, is_wall_contact=False):
        """Build 942-dim ego obs with total/road/center/road/total lookahead."""
        return self.build(
            vinfo, progress, step_count, max_steps,
            prev_steer=prev_steer, prev_accel=prev_accel,
            is_off_course=is_off_course,
            is_wall_contact=is_wall_contact,
            lookahead5=True,
        )

    def build_multicar(self, vinfo, progress, step_count, max_steps,
                       prev_steer=0.0, prev_accel=0.0,
                       is_off_course=False, is_wall_contact=False,
                       opponent_vinfos=None, ego_s_m=0.0, opp_s_ms=None,
                       track_length=4221.4, car_contact=False):
        """Build 655-dim feature vector with opponent observations.

        Base 573 dims from build() + 82 opponent dims:
          F: 9 opponents × 9 (rel_pos/vel/accel in ego frame) = 81
          G: car_contact = 1

        Opponents sorted by absolute track gap (closest first).
        Inactive (None) opponents skipped; remaining slots zero-padded.
        """
        base = self.build(vinfo, progress, step_count, max_steps,
                          prev_steer, prev_accel, is_off_course, is_wall_contact)

        opp_raw = np.zeros(N_OPP_TOTAL + N_CONTACT, dtype=np.float32)

        if opponent_vinfos and opp_s_ms:
            ego_yaw_rad = math.radians(vinfo['rot_z'])
            cos_inv = math.cos(-ego_yaw_rad)
            sin_inv = math.sin(-ego_yaw_rad)
            cos_ego = math.cos(ego_yaw_rad)
            sin_ego = math.sin(ego_yaw_rad)

            # Ego vel/accel in world frame (precompute)
            evx_w = cos_ego * vinfo['vx'] - sin_ego * vinfo['vy']
            evy_w = sin_ego * vinfo['vx'] + cos_ego * vinfo['vy']
            eax_w = cos_ego * vinfo.get('accel_x', 0.0) - sin_ego * vinfo.get('accel_y', 0.0)
            eay_w = sin_ego * vinfo.get('accel_x', 0.0) + cos_ego * vinfo.get('accel_y', 0.0)
            eaz_w = vinfo.get('accel_z', 0.0)
            ego_z = self._z_with_lookahead_offset(vinfo.get('z', 0.0))

            # Sort active opponents by track gap
            ranked = []
            for i, (ov, os_m) in enumerate(zip(opponent_vinfos, opp_s_ms)):
                if ov is None:
                    continue
                gap = _wrap_to_half(os_m - ego_s_m, track_length)
                ranked.append((abs(gap), i, ov))
            ranked.sort(key=lambda t: t[0])

            for slot, (_, _, ov) in enumerate(ranked[:N_OPPONENTS]):
                off = slot * OPP_DIMS_PER

                # Relative position (world → ego frame)
                dx_w = ov['x'] - vinfo['x']
                dy_w = ov['y'] - vinfo['y']
                opp_z = self._z_with_lookahead_offset(ov.get('z', 0.0))
                dz_w = opp_z - ego_z
                opp_raw[off + 0] = cos_inv * dx_w - sin_inv * dy_w
                opp_raw[off + 1] = sin_inv * dx_w + cos_inv * dy_w
                opp_raw[off + 2] = dz_w

                # Opponent vel: opp local → world
                opp_yaw = math.radians(ov['rot_z'])
                co, so = math.cos(opp_yaw), math.sin(opp_yaw)
                ovx_w = co * ov['vx'] - so * ov['vy']
                ovy_w = so * ov['vx'] + co * ov['vy']

                # Relative vel (world → ego frame)
                dvx = ovx_w - evx_w
                dvy = ovy_w - evy_w
                opp_raw[off + 3] = cos_inv * dvx - sin_inv * dvy
                opp_raw[off + 4] = sin_inv * dvx + cos_inv * dvy
                opp_raw[off + 5] = ov.get('vz', 0.0) - vinfo.get('vz', 0.0)

                # Opponent accel: opp local → world → ego frame
                oax_w = co * ov.get('accel_x', 0.0) - so * ov.get('accel_y', 0.0)
                oay_w = so * ov.get('accel_x', 0.0) + co * ov.get('accel_y', 0.0)
                dax = oax_w - eax_w
                day = oay_w - eay_w
                opp_raw[off + 6] = cos_inv * dax - sin_inv * day
                opp_raw[off + 7] = sin_inv * dax + cos_inv * day
                opp_raw[off + 8] = ov.get('accel_z', 0.0) - eaz_w

        opp_raw[N_OPP_TOTAL] = 1.0 if car_contact else 0.0

        # Z-score normalize opponent features
        opp_norm = (opp_raw - OPP_ZSCORE_MEAN) / OPP_ZSCORE_STD
        opp_norm = np.nan_to_num(opp_norm, nan=0.0, posinf=5.0, neginf=-5.0)

        return np.concatenate([base, opp_norm])

    def build_multicar_mc4_phase1(self, vinfo, progress, step_count, max_steps,
                                  prev_steer=0.0, prev_accel=0.0,
                                  is_off_course=False, is_wall_contact=False,
                                  opponent_vinfos=None, ego_s_m=0.0,
                                  opp_s_ms=None, track_length=4221.4):
        """Build 609-dim 4-car phase1 observation.

        Layout:
          base solo obs (573)
          + slot0 nearest front opponent (10)
          + slot1 nearest rear opponent (10)
          + slot2 remaining opponent (10)
          + global interaction summary (6)
        """
        base = self.build(vinfo, progress, step_count, max_steps,
                          prev_steer, prev_accel, is_off_course, is_wall_contact)

        tail_raw = np.zeros(MC4_PHASE1_TOTAL_DIMS + MC4_PHASE1_GLOBAL_DIMS,
                            dtype=np.float32)
        if not opponent_vinfos or not opp_s_ms:
            return np.concatenate([base, tail_raw])

        ego_yaw_rad = math.radians(vinfo['rot_z'])
        cos_inv = math.cos(-ego_yaw_rad)
        sin_inv = math.sin(-ego_yaw_rad)
        cos_ego = math.cos(ego_yaw_rad)
        sin_ego = math.sin(ego_yaw_rad)

        evx_w = cos_ego * vinfo['vx'] - sin_ego * vinfo['vy']
        evy_w = sin_ego * vinfo['vx'] + cos_ego * vinfo['vy']

        lane_half_width = 0.5 * 1.703 + 1.15
        side_y_thresh = 1.5
        side_x_window = 12.0
        front_idx = None
        rear_idx = None
        closest_front_gap = None
        closest_rear_gap = None
        records = []

        for ov, os_m in zip(opponent_vinfos, opp_s_ms):
            if ov is None:
                continue
            gap_m = _wrap_to_half(os_m - ego_s_m, track_length)
            dx_w = ov['x'] - vinfo['x']
            dy_w = ov['y'] - vinfo['y']
            rel_x = cos_inv * dx_w - sin_inv * dy_w
            rel_y = sin_inv * dx_w + cos_inv * dy_w

            opp_yaw = math.radians(ov['rot_z'])
            co = math.cos(opp_yaw)
            so = math.sin(opp_yaw)
            ovx_w = co * ov['vx'] - so * ov['vy']
            ovy_w = so * ov['vx'] + co * ov['vy']
            rel_vx = cos_inv * (ovx_w - evx_w) - sin_inv * (ovy_w - evy_w)
            rel_vy = sin_inv * (ovx_w - evx_w) + cos_inv * (ovy_w - evy_w)

            heading_diff = _wrap_to_pi(opp_yaw - ego_yaw_rad)
            approaching_front = rel_x > 0.0 and rel_vx < -1e-3
            approaching_rear = rel_x < 0.0 and rel_vx > 1e-3
            if approaching_front:
                ttc_s = rel_x / max(1e-3, -rel_vx)
            elif approaching_rear:
                ttc_s = (-rel_x) / max(1e-3, rel_vx)
            else:
                ttc_s = 10.0

            record = {
                'gap_m': float(np.clip(gap_m, -150.0, 150.0)),
                'rel_x': float(np.clip(rel_x, -80.0, 80.0)),
                'rel_y': float(np.clip(rel_y, -20.0, 20.0)),
                'rel_vx': float(np.clip(rel_vx, -30.0, 30.0)),
                'rel_vy': float(np.clip(rel_vy, -15.0, 15.0)),
                'heading_sin': math.sin(heading_diff),
                'heading_cos': math.cos(heading_diff),
                'ttc_s': float(np.clip(ttc_s, 0.0, 10.0)),
                'lateral_overlap': 1.0 if abs(rel_y) < lane_half_width else 0.0,
                'is_present': 1.0,
            }
            idx = len(records)
            records.append(record)
            if gap_m > 0.0 and (closest_front_gap is None or gap_m < closest_front_gap):
                closest_front_gap = gap_m
                front_idx = idx
            if gap_m < 0.0 and (closest_rear_gap is None or gap_m > closest_rear_gap):
                closest_rear_gap = gap_m
                rear_idx = idx

        slot_indices = []
        used = set()
        for idx in (front_idx, rear_idx):
            if idx is not None and idx not in used:
                slot_indices.append(idx)
                used.add(idx)
            else:
                slot_indices.append(None)
        remaining = [i for i in range(len(records)) if i not in used]
        remaining.sort(key=lambda i: abs(records[i]['gap_m']))
        slot_indices.append(remaining[0] if remaining else None)

        for slot, rec_idx in enumerate(slot_indices):
            if rec_idx is None:
                continue
            rec = records[rec_idx]
            off = slot * MC4_PHASE1_OPP_DIMS_PER
            slot_raw = np.array([
                rec['rel_x'],
                rec['rel_y'],
                rec['rel_vx'],
                rec['rel_vy'],
                rec['gap_m'],
                rec['heading_sin'],
                rec['heading_cos'],
                rec['ttc_s'],
                rec['lateral_overlap'],
                rec['is_present'],
            ], dtype=np.float32)
            slot_mean = MC4_PHASE1_ZSCORE_MEAN[off:off + MC4_PHASE1_OPP_DIMS_PER]
            slot_std = MC4_PHASE1_ZSCORE_STD[off:off + MC4_PHASE1_OPP_DIMS_PER]
            tail_raw[off:off + MC4_PHASE1_OPP_DIMS_PER] = (
                slot_raw - slot_mean) / slot_std

        front_gap = float(np.clip(closest_front_gap, 0.0, 150.0)) if closest_front_gap is not None else 150.0
        rear_gap = float(np.clip(-closest_rear_gap, 0.0, 150.0)) if closest_rear_gap is not None else 150.0
        front_closing = 0.0
        rear_closing = 0.0
        if front_idx is not None:
            front_closing = float(np.clip(max(0.0, -records[front_idx]['rel_vx']), 0.0, 30.0))
        if rear_idx is not None:
            rear_closing = float(np.clip(max(0.0, records[rear_idx]['rel_vx']), 0.0, 30.0))
        left_occupied = 1.0 if any(
            rec['rel_y'] > side_y_thresh and abs(rec['rel_x']) < side_x_window
            for rec in records
        ) else 0.0
        right_occupied = 1.0 if any(
            rec['rel_y'] < -side_y_thresh and abs(rec['rel_x']) < side_x_window
            for rec in records
        ) else 0.0

        global_raw = np.array([
            front_gap,
            rear_gap,
            front_closing,
            rear_closing,
            left_occupied,
            right_occupied,
        ], dtype=np.float32)
        g_off = MC4_PHASE1_TOTAL_DIMS
        g_mean = MC4_PHASE1_ZSCORE_MEAN[g_off:g_off + MC4_PHASE1_GLOBAL_DIMS]
        g_std = MC4_PHASE1_ZSCORE_STD[g_off:g_off + MC4_PHASE1_GLOBAL_DIMS]
        tail_raw[g_off:g_off + MC4_PHASE1_GLOBAL_DIMS] = (
            global_raw - g_mean) / g_std

        tail_raw = np.nan_to_num(tail_raw, nan=0.0, posinf=5.0, neginf=-5.0)
        return np.concatenate([base, tail_raw])

    def _build_multicar_mc7_direct_impl(self, vinfo, progress, step_count, max_steps,
                                        prev_steer=0.0, prev_accel=0.0,
                                        is_off_course=False, is_wall_contact=False,
                                        opponent_vinfos=None, ego_s_m=0.0,
                                        opp_s_ms=None, track_length=4221.4,
                                        include_distance=False,
                                        include_accel=False,
                                        include_temporal=False,
                                        ego_control_history=None):
        base = self.build(vinfo, progress, step_count, max_steps,
                          prev_steer, prev_accel, is_off_course, is_wall_contact)
        if include_temporal:
            opp_dims = MC7_DIRECT675_OPP_DIMS_PER
            total_dims = MC7_DIRECT675_TOTAL_DIMS + MC7_DIRECT675_GLOBAL_DIMS + MC7_DIRECT675_EGO_HISTORY_DIMS
            z_mean = MC7_DIRECT675_ZSCORE_MEAN
            z_std = MC7_DIRECT675_ZSCORE_STD
        elif include_accel:
            opp_dims = MC7_DIRECT657_OPP_DIMS_PER
            total_dims = MC7_DIRECT657_TOTAL_DIMS + MC7_DIRECT657_GLOBAL_DIMS
            z_mean = MC7_DIRECT657_ZSCORE_MEAN
            z_std = MC7_DIRECT657_ZSCORE_STD
        elif include_distance:
            opp_dims = MC7_DIRECT_OPP_DIMS_PER
            total_dims = MC7_DIRECT_TOTAL_DIMS + MC7_DIRECT_GLOBAL_DIMS
            z_mean = MC7_DIRECT_ZSCORE_MEAN
            z_std = MC7_DIRECT_ZSCORE_STD
        else:
            opp_dims = MC7_PHASE1_OPP_DIMS_PER
            total_dims = MC7_PHASE1_TOTAL_DIMS + MC7_PHASE1_GLOBAL_DIMS
            z_mean = MC7_PHASE1_ZSCORE_MEAN
            z_std = MC7_PHASE1_ZSCORE_STD

        tail_raw = np.zeros(total_dims, dtype=np.float32)
        if not opponent_vinfos or not opp_s_ms:
            if include_temporal and ego_control_history is not None:
                hist_off = MC7_DIRECT675_TOTAL_DIMS + MC7_DIRECT675_GLOBAL_DIMS
                hist_raw = np.array(ego_control_history, dtype=np.float32)
                hist_mean = z_mean[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS]
                hist_std = z_std[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS]
                tail_raw[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS] = (
                    hist_raw - hist_mean) / hist_std
            return np.concatenate([base, tail_raw])

        ego_yaw_rad = math.radians(vinfo['rot_z'])
        cos_inv = math.cos(-ego_yaw_rad)
        sin_inv = math.sin(-ego_yaw_rad)
        cos_ego = math.cos(ego_yaw_rad)
        sin_ego = math.sin(ego_yaw_rad)

        evx_w = cos_ego * vinfo['vx'] - sin_ego * vinfo['vy']
        evy_w = sin_ego * vinfo['vx'] + cos_ego * vinfo['vy']
        eax_w = cos_ego * vinfo.get('accel_x', 0.0) - sin_ego * vinfo.get('accel_y', 0.0)
        eay_w = sin_ego * vinfo.get('accel_x', 0.0) + cos_ego * vinfo.get('accel_y', 0.0)
        # MORAI sim sends ang_v* in deg/s already (see comment in build() at
        # line 605). Do NOT apply math.degrees() — it over-converts by ×57.3.
        ego_yaw_rate = float(vinfo.get('ang_vz', 0.0))

        lane_half_width = 0.5 * 1.703 + 1.15
        side_y_thresh = 1.5
        side_x_window = 12.0
        records = []

        for ov, os_m in zip(opponent_vinfos, opp_s_ms):
            if ov is None:
                continue
            gap_m = _wrap_to_half(os_m - ego_s_m, track_length)
            dx_w = ov['x'] - vinfo['x']
            dy_w = ov['y'] - vinfo['y']
            rel_x = cos_inv * dx_w - sin_inv * dy_w
            rel_y = sin_inv * dx_w + cos_inv * dy_w

            opp_yaw = math.radians(ov['rot_z'])
            co = math.cos(opp_yaw)
            so = math.sin(opp_yaw)
            ovx_w = co * ov['vx'] - so * ov['vy']
            ovy_w = so * ov['vx'] + co * ov['vy']
            rel_vx = cos_inv * (ovx_w - evx_w) - sin_inv * (ovy_w - evy_w)
            rel_vy = sin_inv * (ovx_w - evx_w) + cos_inv * (ovy_w - evy_w)
            oax_w = co * ov.get('accel_x', 0.0) - so * ov.get('accel_y', 0.0)
            oay_w = so * ov.get('accel_x', 0.0) + co * ov.get('accel_y', 0.0)
            rel_ax = cos_inv * (oax_w - eax_w) - sin_inv * (oay_w - eay_w)
            rel_ay = sin_inv * (oax_w - eax_w) + cos_inv * (oay_w - eay_w)

            heading_diff = _wrap_to_pi(opp_yaw - ego_yaw_rad)
            approaching_front = rel_x > 0.0 and rel_vx < -1e-3
            approaching_rear = rel_x < 0.0 and rel_vx > 1e-3
            if approaching_front:
                ttc_s = rel_x / max(1e-3, -rel_vx)
            elif approaching_rear:
                ttc_s = (-rel_x) / max(1e-3, rel_vx)
            else:
                ttc_s = 10.0

            record = {
                'gap_m': float(np.clip(gap_m, -150.0, 150.0)),
                'rel_x': float(np.clip(rel_x, -80.0, 80.0)),
                'rel_y': float(np.clip(rel_y, -20.0, 20.0)),
                'distance_m': float(np.clip(math.hypot(rel_x, rel_y), 0.0, 100.0)),
                'rel_vx': float(np.clip(rel_vx, -30.0, 30.0)),
                'rel_vy': float(np.clip(rel_vy, -15.0, 15.0)),
                'rel_ax': float(np.clip(rel_ax, -30.0, 30.0)),
                'rel_ay': float(np.clip(rel_ay, -30.0, 30.0)),
                'heading_sin': math.sin(heading_diff),
                'heading_cos': math.cos(heading_diff),
                'ttc_s': float(np.clip(ttc_s, 0.0, 10.0)),
                'lateral_overlap': 1.0 if abs(rel_y) < lane_half_width else 0.0,
                'is_present': 1.0,
                'rel_yaw_rate_dps': float(np.clip(float(ov.get('ang_vz', 0.0)) - ego_yaw_rate, -180.0, 180.0)),
                'opp_longitudinal_accel_mps2': float(np.clip(ov.get('accel_x', 0.0), -15.0, 15.0)),
            }
            idx = len(records)
            records.append(record)
        front_records = [(rec['gap_m'], idx) for idx, rec in enumerate(records) if rec['gap_m'] > 0.0]
        rear_records = [(-rec['gap_m'], idx) for idx, rec in enumerate(records) if rec['gap_m'] < 0.0]
        left_records = [
            (abs(rec['rel_x']), idx)
            for idx, rec in enumerate(records)
            if rec['rel_y'] > side_y_thresh and abs(rec['rel_x']) < side_x_window
        ]
        right_records = [
            (abs(rec['rel_x']), idx)
            for idx, rec in enumerate(records)
            if rec['rel_y'] < -side_y_thresh and abs(rec['rel_x']) < side_x_window
        ]

        front_records.sort(key=lambda x: x[0])
        rear_records.sort(key=lambda x: x[0])
        left_records.sort(key=lambda x: x[0])
        right_records.sort(key=lambda x: x[0])

        nearest_records = sorted(
            ((abs(rec['gap_m']), idx) for idx, rec in enumerate(records)),
            key=lambda x: x[0]
        )
        slot_indices = [nearest_records[i][1] if i < len(nearest_records) else None
                        for i in range(MC7_PHASE1_N_OPPONENTS)]

        for slot, rec_idx in enumerate(slot_indices):
            if rec_idx is None:
                continue
            rec = records[rec_idx]
            off = slot * opp_dims
            values = [
                rec['rel_x'],
                rec['rel_y'],
            ]
            if include_distance or include_temporal:
                values.append(rec['distance_m'])
            values.extend([
                rec['rel_vx'],
                rec['rel_vy'],
            ])
            if include_accel or include_temporal:
                values.extend([
                    rec['rel_ax'],
                    rec['rel_ay'],
                ])
            values.extend([
                rec['gap_m'],
                rec['heading_sin'],
                rec['heading_cos'],
                rec['ttc_s'],
                rec['lateral_overlap'],
                rec['is_present'],
            ])
            if include_temporal:
                values.extend([
                    rec['rel_yaw_rate_dps'],
                    rec['opp_longitudinal_accel_mps2'],
                ])
            slot_raw = np.array(values, dtype=np.float32)
            slot_mean = z_mean[off:off + opp_dims]
            slot_std = z_std[off:off + opp_dims]
            tail_raw[off:off + opp_dims] = (
                slot_raw - slot_mean) / slot_std

        front_gap = float(np.clip(front_records[0][0], 0.0, 150.0)) if front_records else 150.0
        rear_gap = float(np.clip(rear_records[0][0], 0.0, 150.0)) if rear_records else 150.0
        front_closing = 0.0
        rear_closing = 0.0
        if front_records:
            front_rec = records[front_records[0][1]]
            front_closing = float(np.clip(max(0.0, -front_rec['rel_vx']), 0.0, 30.0))
        if rear_records:
            rear_rec = records[rear_records[0][1]]
            rear_closing = float(np.clip(max(0.0, rear_rec['rel_vx']), 0.0, 30.0))
        left_occupied = 1.0 if left_records else 0.0
        right_occupied = 1.0 if right_records else 0.0

        global_raw = np.array([
            front_gap,
            rear_gap,
            front_closing,
            rear_closing,
            left_occupied,
            right_occupied,
        ], dtype=np.float32)
        if include_temporal:
            g_off = MC7_DIRECT675_TOTAL_DIMS
        elif include_accel:
            g_off = MC7_DIRECT657_TOTAL_DIMS
        else:
            g_off = (MC7_DIRECT_TOTAL_DIMS if include_distance else MC7_PHASE1_TOTAL_DIMS)
        g_mean = z_mean[g_off:g_off + MC7_PHASE1_GLOBAL_DIMS]
        g_std = z_std[g_off:g_off + MC7_PHASE1_GLOBAL_DIMS]
        tail_raw[g_off:g_off + MC7_PHASE1_GLOBAL_DIMS] = (
            global_raw - g_mean) / g_std

        if include_temporal and ego_control_history is not None:
            hist_off = MC7_DIRECT675_TOTAL_DIMS + MC7_DIRECT675_GLOBAL_DIMS
            hist_raw = np.array(ego_control_history, dtype=np.float32)
            hist_mean = z_mean[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS]
            hist_std = z_std[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS]
            tail_raw[hist_off:hist_off + MC7_DIRECT675_EGO_HISTORY_DIMS] = (
                hist_raw - hist_mean) / hist_std

        tail_raw = np.nan_to_num(tail_raw, nan=0.0, posinf=5.0, neginf=-5.0)
        return np.concatenate([base, tail_raw])

    def build_multicar_mc7_phase1(self, vinfo, progress, step_count, max_steps,
                                  prev_steer=0.0, prev_accel=0.0,
                                  is_off_course=False, is_wall_contact=False,
                                  opponent_vinfos=None, ego_s_m=0.0,
                                  opp_s_ms=None, track_length=4221.4):
        """Build 639-dim 7-car phase1 observation."""
        return self._build_multicar_mc7_direct_impl(
            vinfo, progress, step_count, max_steps,
            prev_steer=prev_steer, prev_accel=prev_accel,
            is_off_course=is_off_course, is_wall_contact=is_wall_contact,
            opponent_vinfos=opponent_vinfos, ego_s_m=ego_s_m,
            opp_s_ms=opp_s_ms, track_length=track_length,
            include_distance=False,
        )

    def build_multicar_mc7_direct(self, vinfo, progress, step_count, max_steps,
                                  prev_steer=0.0, prev_accel=0.0,
                                  is_off_course=False, is_wall_contact=False,
                                  opponent_vinfos=None, ego_s_m=0.0,
                                  opp_s_ms=None, track_length=4221.4):
        """Build 645-dim direct-interaction observation with explicit distance."""
        return self._build_multicar_mc7_direct_impl(
            vinfo, progress, step_count, max_steps,
            prev_steer=prev_steer, prev_accel=prev_accel,
            is_off_course=is_off_course, is_wall_contact=is_wall_contact,
            opponent_vinfos=opponent_vinfos, ego_s_m=ego_s_m,
            opp_s_ms=opp_s_ms, track_length=track_length,
            include_distance=True,
        )

    def build_multicar_mc7_direct657(self, vinfo, progress, step_count, max_steps,
                                     prev_steer=0.0, prev_accel=0.0,
                                     is_off_course=False, is_wall_contact=False,
                                     opponent_vinfos=None, ego_s_m=0.0,
                                     opp_s_ms=None, track_length=4221.4):
        """Build 657-dim direct-interaction observation with opponent accel only."""
        return self._build_multicar_mc7_direct_impl(
            vinfo, progress, step_count, max_steps,
            prev_steer=prev_steer, prev_accel=prev_accel,
            is_off_course=is_off_course, is_wall_contact=is_wall_contact,
            opponent_vinfos=opponent_vinfos, ego_s_m=ego_s_m,
            opp_s_ms=opp_s_ms, track_length=track_length,
            include_distance=True,
            include_accel=True,
        )

    def build_multicar_freespace(self, vinfo, progress, step_count, max_steps,
                                 prev_steer=0.0, prev_accel=0.0,
                                 is_off_course=False, is_wall_contact=False,
                                 opponent_vinfos=None, ego_s_m=0.0,
                                 opp_s_ms=None, track_length=4221.4):
        """Build 703-dim observation: 573 base + 120 free-space + 10 Frenet.

        Free-space lookahead: at each of 60 lookahead points, the available
        clearance left and right from ego's current lateral position,
        considering both walls and opponent cars.

        Frenet kinematics: nearest front and rear opponent with track-relative
        distance, lateral offset, relative speed, and TTC.
        """
        base = self.build(vinfo, progress, step_count, max_steps,
                          prev_steer, prev_accel, is_off_course, is_wall_contact)

        tail = np.zeros(FREESPACE_TOTAL_TAIL, dtype=np.float32)

        # ── Ego state ────────────────────────────────────────────────
        x, y = vinfo['x'], vinfo['y']
        ego_lat = self._geo.get_signed_lateral_offset(x, y)
        ego_start_idx = self._geo.nearest_centerline_idx(x, y)
        forward_speed = max(float(vinfo['vx']), 0.0)

        # Ego speed in track frame (longitudinal / lateral)
        ego_yaw_rad = math.radians(vinfo['rot_z'])
        cos_e = math.cos(ego_yaw_rad)
        sin_e = math.sin(ego_yaw_rad)
        evx_w = cos_e * vinfo['vx'] - sin_e * vinfo['vy']
        evy_w = sin_e * vinfo['vx'] + cos_e * vinfo['vy']
        ego_tdx, ego_tdy = self._geo.get_track_direction(x, y)
        ego_speed_s = evx_w * ego_tdx + evy_w * ego_tdy
        ego_speed_d = -evx_w * ego_tdy + evy_w * ego_tdx

        # Lookahead spacing (same formula as track lookahead)
        if forward_speed > 0.5:
            spacing_m = max(forward_speed * 6.0 / FREESPACE_N_LOOKAHEAD, 0.5)
        else:
            spacing_m = 5.0

        # ── Precompute opponent data ─────────────────────────────────
        car_hw = FREESPACE_CAR_HALF_W
        car_hl = FREESPACE_CAR_HALF_L
        opp_records = []

        if opponent_vinfos and opp_s_ms:
            for ov, os_m in zip(opponent_vinfos, opp_s_ms):
                if ov is None:
                    continue
                gap_m = _wrap_to_half(os_m - ego_s_m, track_length)
                opp_lat = self._geo.get_signed_lateral_offset(
                    ov['x'], ov['y'])

                # Opponent speed in track frame
                opp_yaw = math.radians(ov['rot_z'])
                co = math.cos(opp_yaw)
                so = math.sin(opp_yaw)
                ovx_w = co * ov['vx'] - so * ov['vy']
                ovy_w = so * ov['vx'] + co * ov['vy']
                otdx, otdy = self._geo.get_track_direction(
                    ov['x'], ov['y'])
                opp_speed_s = ovx_w * otdx + ovy_w * otdy
                opp_speed_d = -ovx_w * otdy + ovy_w * otdx

                opp_records.append({
                    'gap_m': gap_m,
                    'lat': opp_lat,
                    'speed_s': opp_speed_s,
                    'speed_d': opp_speed_d,
                })

        # ── Part A: Free-space lookahead (120 dims) ──────────────────
        # Positive lateral = right of track direction
        # free_left  = space from ego to nearest obstacle on LEFT
        # free_right = space from ego to nearest obstacle on RIGHT
        margin = spacing_m * 0.5

        for i in range(FREESPACE_N_LOOKAHEAD):
            point_dist = (i + 1) * spacing_m
            idx = self._geo.find_idx_at_distance(ego_start_idx, point_dist)
            hw = self._geo.half_width_at_index(idx)

            # Default: ego to walls
            free_left = ego_lat + hw       # ego to left wall (at -hw)
            free_right = hw - ego_lat      # ego to right wall (at +hw)

            for od in opp_records:
                gap = od['gap_m']
                # Skip opponents well behind ego
                if gap < -car_hl:
                    continue
                # Check longitudinal overlap with this lookahead point
                dist_to_opp = abs(gap - point_dist)
                if dist_to_opp > car_hl + margin:
                    continue

                opp_left_edge = od['lat'] - car_hw
                opp_right_edge = od['lat'] + car_hw

                if ego_lat >= opp_left_edge and ego_lat <= opp_right_edge:
                    # Ego directly behind opponent — both sides blocked
                    free_left = 0.0
                    free_right = 0.0
                elif opp_right_edge < ego_lat:
                    # Opponent to the LEFT of ego
                    space = ego_lat - opp_right_edge
                    free_left = min(free_left, space)
                else:
                    # Opponent to the RIGHT of ego
                    space = opp_left_edge - ego_lat
                    free_right = min(free_right, space)

            off = i * FREESPACE_DIMS_PER_POINT
            tail[off] = float(np.clip(free_left, 0.0, 10.0))
            tail[off + 1] = float(np.clip(free_right, 0.0, 10.0))

        # ── Part B: Frenet kinematics — nearest front/rear (10 dims) ─
        frenet_off = FREESPACE_LOOKAHEAD_DIMS
        # Defaults for no opponent: far away, no threat
        tail[frenet_off + 0] = 150.0     # front delta_s
        tail[frenet_off + 4] = 10.0      # front ttc
        tail[frenet_off + 5] = -150.0    # rear delta_s
        tail[frenet_off + 9] = 10.0      # rear ttc

        if opp_records:
            front_nearest = None
            rear_nearest = None
            for od in opp_records:
                gap = od['gap_m']
                if gap > 0:
                    if front_nearest is None or gap < front_nearest['gap_m']:
                        front_nearest = od
                else:
                    if rear_nearest is None or gap > rear_nearest['gap_m']:
                        rear_nearest = od

            for slot, nearest in enumerate([front_nearest, rear_nearest]):
                if nearest is None:
                    continue
                off = frenet_off + slot * 5
                delta_s = nearest['gap_m']
                delta_d = nearest['lat'] - ego_lat
                delta_v_s = ego_speed_s - nearest['speed_s']
                delta_v_d = nearest['speed_d'] - ego_speed_d

                if delta_s > 0 and delta_v_s > 0.1:
                    ttc = delta_s / delta_v_s
                elif delta_s < 0 and delta_v_s < -0.1:
                    ttc = abs(delta_s) / abs(delta_v_s)
                else:
                    ttc = 10.0

                tail[off] = float(np.clip(delta_s, -150.0, 150.0))
                tail[off + 1] = float(np.clip(delta_d, -10.0, 10.0))
                tail[off + 2] = float(np.clip(delta_v_s, -30.0, 30.0))
                tail[off + 3] = float(np.clip(delta_v_d, -10.0, 10.0))
                tail[off + 4] = float(np.clip(ttc, 0.0, 10.0))

        # Z-score normalize the tail
        tail = (tail - FREESPACE_ZSCORE_MEAN) / FREESPACE_ZSCORE_STD

        return np.concatenate([base, tail])

    def build_multicar_mc7_direct675(self, vinfo, progress, step_count, max_steps,
                                     prev_steer=0.0, prev_accel=0.0,
                                     is_off_course=False, is_wall_contact=False,
                                     opponent_vinfos=None, ego_s_m=0.0,
                                     opp_s_ms=None, track_length=4221.4,
                                     ego_control_history=None):
        """Build 675-dim direct-interaction observation with temporal hints."""
        return self._build_multicar_mc7_direct_impl(
            vinfo, progress, step_count, max_steps,
            prev_steer=prev_steer, prev_accel=prev_accel,
            is_off_course=is_off_course, is_wall_contact=is_wall_contact,
            opponent_vinfos=opponent_vinfos, ego_s_m=ego_s_m,
            opp_s_ms=opp_s_ms, track_length=track_length,
            include_distance=True,
            include_temporal=True,
            ego_control_history=ego_control_history,
        )
