"""Viewer-faithful random scene samplers for multicar training.

These samplers mirror the logic in:
- tools/spawn_1v1_random_viewer.html
- tools/spawn_1v2_random_viewer.html
- tools/spawn_1v3_random_viewer.html
- tools/spawn_1v6_random_viewer.html
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


SAFE_RANGES = [
    (0.014, 0.093),
    (0.132, 0.276),
    (0.314, 0.381),
    (0.417, 0.431),
    (0.541, 0.578),
    (0.617, 0.693),
    (0.842, 0.867),
    (0.906, 0.973),
]
OPP_CONSERVATIVE_LAT_ABS_MAX = 2.0
MIN_OPP_TO_OPP_M = 6.0

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPAWN_POOL = _ROOT / "data" / "spawn_pool_2m.json"
_SPAWN_POOL_CACHE = None


@dataclass(frozen=True)
class SpawnPoint:
    id: int
    x: float
    y: float
    z: float
    heading: float
    cl_idx: int
    lateral_offset: float


def _normalize_cl_idx(cl_idx: int, n_centerline: int) -> int:
    value = int(round(cl_idx)) % n_centerline
    if value < 0:
        value += n_centerline
    return value


def _progress_at_cl(cl_idx: int, n_centerline: int) -> float:
    return _normalize_cl_idx(cl_idx, n_centerline) / float(n_centerline)


def _in_safe_range(progress: float) -> bool:
    return any(lo <= progress <= hi for lo, hi in SAFE_RANGES)


def _sort_by_center(row: list[SpawnPoint]) -> list[SpawnPoint]:
    return sorted(row, key=lambda p: (abs(p.lateral_offset), p.lateral_offset))


def _pick_ego_spawn(row: list[SpawnPoint]) -> SpawnPoint:
    return _sort_by_center(row)[0]


def infer_lane_target_from_name(name: str | Path | None) -> float:
    stem = Path(str(name or '')).stem.lower()
    if 'left' in stem:
        return 2.0
    if 'right' in stem:
        return -2.0
    return 0.0


def _pick_conservative_opponent_spawn(
    row: list[SpawnPoint], rng: random.Random, target_lat: float | None = None
) -> SpawnPoint:
    del rng
    if target_lat is None:
        return _sort_by_center(row)[0]
    return sorted(
        row,
        key=lambda p: (
            abs(p.lateral_offset - float(target_lat)),
            abs(p.lateral_offset),
            p.lateral_offset,
        ),
    )[0]


def _sample_gap_cl(
    rng: random.Random, min_gap_m: float, max_gap_m: float, spacing_m: float
) -> int:
    min_cl = max(1, math.ceil(min_gap_m / spacing_m))
    max_cl = max(min_cl, math.floor(max_gap_m / spacing_m))
    return rng.randint(min_cl, max_cl)


def _sample_gap_sequence_cl(
    rng: random.Random, gap_ranges_m: list[tuple[float, float]], spacing_m: float
) -> list[int] | None:
    min_sep_cl = max(1, math.ceil(MIN_OPP_TO_OPP_M / spacing_m))
    gaps = []
    prev_cl = 0
    for idx, (min_m, max_m) in enumerate(gap_ranges_m):
        base_min_cl = max(1, math.ceil(min_m / spacing_m))
        base_max_cl = max(base_min_cl, math.floor(max_m / spacing_m))
        lo = base_min_cl if idx == 0 else max(base_min_cl, prev_cl + min_sep_cl)
        hi = base_max_cl
        if lo > hi:
            return None
        gap_cl = rng.randint(lo, hi)
        gaps.append(gap_cl)
        prev_cl = gap_cl
    return gaps


def _load_spawn_pool(pool_json: Path | None = None):
    global _SPAWN_POOL_CACHE
    pool_json = Path(pool_json or _DEFAULT_SPAWN_POOL)
    cache_key = str(pool_json.resolve())
    if _SPAWN_POOL_CACHE is not None and _SPAWN_POOL_CACHE["key"] == cache_key:
        return _SPAWN_POOL_CACHE["value"]

    data = json.loads(pool_json.read_text())
    spacing_m = float(data.get("info", {}).get("longitudinal_spacing_m", 2.0))
    centerline = data.get("centerline", [])
    n_centerline = len(centerline)
    rows: dict[int, list[SpawnPoint]] = {}
    for item in data.get("points", []):
        point = SpawnPoint(
            id=int(item["id"]),
            x=float(item["x"]),
            y=float(item["y"]),
            z=float(item.get("z", 0.0)),
            heading=float(item.get("heading", 0.0)),
            cl_idx=int(item["cl_idx"]),
            lateral_offset=float(item["lateral_offset"]),
        )
        rows.setdefault(point.cl_idx, []).append(point)
    for row in rows.values():
        row.sort(key=lambda p: p.lateral_offset)
    safe_cl_idxs = sorted(
        cl_idx for cl_idx in rows
        if _in_safe_range(_progress_at_cl(cl_idx, n_centerline))
    )

    value = {
        "spacing_m": spacing_m,
        "n_centerline": n_centerline,
        "rows": rows,
        "safe_cl_idxs": safe_cl_idxs,
    }
    _SPAWN_POOL_CACHE = {"key": cache_key, "value": value}
    return value


def _scene_to_targets(scene: dict, *, z_lift: float) -> dict[int, dict]:
    order = [k for k in ("ego", "opp1", "opp2", "opp3", "opp4", "opp5", "opp6") if k in scene]
    targets = {}
    for car_i, key in enumerate(order):
        sp = scene[key]
        targets[car_i] = {
            "x": sp.x,
            "y": sp.y,
            "z": sp.z + z_lift,
            "h": sp.heading,
            "progress": _progress_at_cl(sp.cl_idx, scene["_n_centerline"]),
        }
    return targets


def _sample_1v0(rows, safe_cl_idxs, n_centerline: int, rng: random.Random):
    for _ in range(256):
        ego_cl = rng.choice(safe_cl_idxs)
        ego_row = rows.get(ego_cl) or []
        if not ego_row:
            continue
        return {"ego": _pick_ego_spawn(ego_row), "_n_centerline": n_centerline}
    return None


def _sample_1v1(rows, spacing_m: float, safe_cl_idxs, n_centerline: int, rng: random.Random,
                lane_targets: list[float] | None = None):
    min_gap_m = 12.0
    max_gap_m = 20.0
    for _ in range(256):
        ego_cl = rng.choice(safe_cl_idxs)
        ego_row = rows.get(ego_cl) or []
        if not ego_row:
            continue
        ego = _pick_ego_spawn(ego_row)
        gap_cl = _sample_gap_cl(rng, min_gap_m, max_gap_m, spacing_m)
        opp_cl = _normalize_cl_idx(ego.cl_idx + gap_cl, n_centerline)
        if not _in_safe_range(_progress_at_cl(opp_cl, n_centerline)):
            continue
        opp_row = rows.get(opp_cl) or []
        if not opp_row:
            continue
        target_lat = lane_targets[1] if lane_targets and len(lane_targets) > 1 else None
        opp = _pick_conservative_opponent_spawn(opp_row, rng, target_lat=target_lat)
        return {"ego": ego, "opp1": opp, "_n_centerline": n_centerline}
    return None


def _sample_1v2(rows, spacing_m: float, safe_cl_idxs, n_centerline: int, rng: random.Random,
                lane_targets: list[float] | None = None):
    near_min_gap_m = 12.0
    near_max_gap_m = 20.0
    far_min_gap_m = 24.0
    far_max_gap_m = 36.0
    min_opp_opp_cl = max(1, math.ceil(MIN_OPP_TO_OPP_M / spacing_m))
    for _ in range(256):
        ego_cl = rng.choice(safe_cl_idxs)
        ego_row = rows.get(ego_cl) or []
        if not ego_row:
            continue
        ego = _pick_ego_spawn(ego_row)

        gap1_cl = _sample_gap_cl(rng, near_min_gap_m, near_max_gap_m, spacing_m)
        min_gap2_m = max(far_min_gap_m, (gap1_cl + min_opp_opp_cl) * spacing_m)
        if min_gap2_m > far_max_gap_m:
            continue
        gap2_cl = _sample_gap_cl(rng, min_gap2_m, far_max_gap_m, spacing_m)

        opp1_cl = _normalize_cl_idx(ego.cl_idx + gap1_cl, n_centerline)
        opp2_cl = _normalize_cl_idx(ego.cl_idx + gap2_cl, n_centerline)
        if not _in_safe_range(_progress_at_cl(opp1_cl, n_centerline)):
            continue
        if not _in_safe_range(_progress_at_cl(opp2_cl, n_centerline)):
            continue

        opp1_row = rows.get(opp1_cl) or []
        opp2_row = rows.get(opp2_cl) or []
        if not opp1_row or not opp2_row:
            continue

        target1 = lane_targets[1] if lane_targets and len(lane_targets) > 1 else None
        target2 = lane_targets[2] if lane_targets and len(lane_targets) > 2 else None
        opp1 = _pick_conservative_opponent_spawn(opp1_row, rng, target_lat=target1)
        opp2 = _pick_conservative_opponent_spawn(opp2_row, rng, target_lat=target2)
        if math.hypot(opp2.x - opp1.x, opp2.y - opp1.y) < MIN_OPP_TO_OPP_M:
            continue
        return {"ego": ego, "opp1": opp1, "opp2": opp2, "_n_centerline": n_centerline}
    return None


def _sample_1v3(rows, spacing_m: float, safe_cl_idxs, n_centerline: int, rng: random.Random,
                lane_targets: list[float] | None = None):
    near_min_gap_m = 12.0
    near_max_gap_m = 20.0
    mid_min_gap_m = 24.0
    mid_max_gap_m = 36.0
    far_min_gap_m = 36.0
    far_max_gap_m = 52.0
    min_opp_opp_cl = max(1, math.ceil(MIN_OPP_TO_OPP_M / spacing_m))
    for _ in range(256):
        ego_cl = rng.choice(safe_cl_idxs)
        ego_row = rows.get(ego_cl) or []
        if not ego_row:
            continue
        ego = _pick_ego_spawn(ego_row)

        gap1 = _sample_gap_cl(rng, near_min_gap_m, near_max_gap_m, spacing_m)
        min_gap2_m = max(mid_min_gap_m, (gap1 + min_opp_opp_cl) * spacing_m)
        if min_gap2_m > mid_max_gap_m:
            continue
        gap2 = _sample_gap_cl(rng, min_gap2_m, mid_max_gap_m, spacing_m)

        min_gap3_m = max(far_min_gap_m, (gap2 + min_opp_opp_cl) * spacing_m)
        if min_gap3_m > far_max_gap_m:
            continue
        gap3 = _sample_gap_cl(rng, min_gap3_m, far_max_gap_m, spacing_m)

        opps = []
        valid = True
        for opp_idx, gap_cl in enumerate([gap1, gap2, gap3], start=1):
            opp_cl = _normalize_cl_idx(ego.cl_idx + gap_cl, n_centerline)
            if not _in_safe_range(_progress_at_cl(opp_cl, n_centerline)):
                valid = False
                break
            row = rows.get(opp_cl) or []
            if not row:
                valid = False
                break
            target_lat = lane_targets[opp_idx] if lane_targets and len(lane_targets) > opp_idx else None
            opps.append(_pick_conservative_opponent_spawn(row, rng, target_lat=target_lat))
        if not valid:
            continue

        all_pts = [ego] + opps
        if any(
            math.hypot(all_pts[j].x - all_pts[i].x, all_pts[j].y - all_pts[i].y) < MIN_OPP_TO_OPP_M
            for i in range(len(all_pts))
            for j in range(i + 1, len(all_pts))
        ):
            continue

        scene = {"ego": ego, "_n_centerline": n_centerline}
        for idx, opp in enumerate(opps, start=1):
            scene[f"opp{idx}"] = opp
        return scene
    return None


def _sample_1v6(rows, spacing_m: float, safe_cl_idxs, n_centerline: int, rng: random.Random,
                lane_targets: list[float] | None = None):
    near_min_gap_m = 12.0
    near_max_gap_m = 20.0
    step_gap_min_m = 10.0
    step_gap_max_m = 18.0
    min_opp_opp_cl = max(1, math.ceil(MIN_OPP_TO_OPP_M / spacing_m))
    for _ in range(512):
        ego_cl = rng.choice(safe_cl_idxs)
        ego_row = rows.get(ego_cl) or []
        if not ego_row:
            continue
        ego = _pick_ego_spawn(ego_row)
        opps = []
        current_cl = ego.cl_idx
        first_gap = _sample_gap_cl(rng, near_min_gap_m, near_max_gap_m, spacing_m)
        current_cl = _normalize_cl_idx(current_cl + first_gap, n_centerline)
        for opp_idx in range(6):
            if opp_idx > 0:
                gap = _sample_gap_cl(
                    rng,
                    max(step_gap_min_m, MIN_OPP_TO_OPP_M),
                    step_gap_max_m,
                    spacing_m,
                )
                gap = max(gap, min_opp_opp_cl)
                current_cl = _normalize_cl_idx(current_cl + gap, n_centerline)

            opp_cl = current_cl
            if not _in_safe_range(_progress_at_cl(opp_cl, n_centerline)):
                opps = []
                break
            row = rows.get(opp_cl) or []
            if not row:
                opps = []
                break
            target_lat = lane_targets[opp_idx + 1] if lane_targets and len(lane_targets) > (opp_idx + 1) else None
            opps.append(_pick_conservative_opponent_spawn(row, rng, target_lat=target_lat))
        if len(opps) != 6:
            continue

        all_pts = [ego] + opps
        if any(
            math.hypot(all_pts[j].x - all_pts[i].x, all_pts[j].y - all_pts[i].y) < MIN_OPP_TO_OPP_M
            for i in range(len(all_pts))
            for j in range(i + 1, len(all_pts))
        ):
            continue

        scene = {"ego": ego, "_n_centerline": n_centerline}
        for idx, opp in enumerate(opps, start=1):
            scene[f"opp{idx}"] = opp
        return scene
    return None


def sample_viewer_scene_targets(
    n_cars: int,
    *,
    rng: random.Random | None = None,
    z_lift: float = 0.2,
    pool_json: Path | None = None,
    lane_targets: list[float] | None = None,
) -> dict[int, dict] | None:
    """Sample full-scene targets matching the viewer rules for the given matchup."""
    rng = rng or random.Random()
    pool = _load_spawn_pool(pool_json)
    rows = pool["rows"]
    spacing_m = float(pool["spacing_m"])
    safe_cl_idxs = pool["safe_cl_idxs"]
    n_centerline = int(pool["n_centerline"])

    if n_cars == 1:
        scene = _sample_1v0(rows, safe_cl_idxs, n_centerline, rng)
    elif n_cars == 2:
        scene = _sample_1v1(rows, spacing_m, safe_cl_idxs, n_centerline, rng, lane_targets=lane_targets)
    elif n_cars == 3:
        scene = _sample_1v2(rows, spacing_m, safe_cl_idxs, n_centerline, rng, lane_targets=lane_targets)
    elif n_cars == 4:
        scene = _sample_1v3(rows, spacing_m, safe_cl_idxs, n_centerline, rng, lane_targets=lane_targets)
    elif n_cars == 7:
        scene = _sample_1v6(rows, spacing_m, safe_cl_idxs, n_centerline, rng, lane_targets=lane_targets)
    else:
        return None

    if scene is None:
        return None
    return _scene_to_targets(scene, z_lift=z_lift)
