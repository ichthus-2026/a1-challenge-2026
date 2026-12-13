"""Static obstacle layout sampling for the obstacle-pass curriculum."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
_SPAWN_POOL_PATH = os.path.join(_REPO_ROOT, 'data', 'spawn_pool_2m.json')
_SPAWN_POOL_CACHE = None


def _load_spawn_pool():
    global _SPAWN_POOL_CACHE
    if _SPAWN_POOL_CACHE is None:
        with open(_SPAWN_POOL_PATH, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        rows_by_cl = {}
        centerline_row = {}
        for point in raw['points']:
            cl_idx = int(point['cl_idx'])
            rows_by_cl.setdefault(cl_idx, []).append(point)
            if abs(float(point.get('lateral_offset', 0.0))) < 1e-6:
                centerline_row.setdefault(cl_idx, point)
        _SPAWN_POOL_CACHE = {
            'info': raw.get('info', {}),
            'points': raw['points'],
            'centerline': raw.get('centerline', []),
            'rows_by_cl': rows_by_cl,
            'centerline_row': centerline_row,
        }
    return _SPAWN_POOL_CACHE


@dataclass
class StaticObstacleLayoutConfig:
    obstacle_count: int = 6
    first_ahead_m_min: float = 35.0
    first_ahead_m_max: float = 55.0
    gap_m_min: float = 15.0
    gap_m_max: float = 40.0
    lateral_offset_max_m: float = 1.2


@dataclass
class RollingStaticObstacleLayoutConfig:
    obstacle_count: int = 6
    first_ahead_m_min: float = 120.0
    first_ahead_m_max: float = 220.0
    gap_m_min: float = 70.0
    gap_m_max: float = 130.0
    respawn_gap_m_min: float = 90.0
    respawn_gap_m_max: float = 160.0
    side_offset_m: float = 1.0


def _clamp_idx(idx: int, n: int) -> int:
    i = idx % n
    return i if i >= 0 else i + n


def _nearest_spawn_by_target(rows_by_cl, centerline_row, points, cl_len, cl_idx, target_offset):
    idx = _clamp_idx(cl_idx, cl_len)
    row = rows_by_cl.get(idx, [])
    if row:
        return min(
            row,
            key=lambda p: abs(float(p.get('lateral_offset', 0.0)) - float(target_offset)),
        )

    best = None
    best_score = 1e9
    for point in points:
        point_idx = int(point['cl_idx'])
        d_idx = min(abs(point_idx - idx), cl_len - abs(point_idx - idx))
        if d_idx > 5:
            continue
        lat = float(point.get('lateral_offset', 0.0))
        score = float(d_idx) * 4.0 + abs(lat - float(target_offset))
        if score < best_score:
            best_score = score
            best = point
    return best or centerline_row.get(idx) or points[0]


def _pick_pattern(rng: np.random.Generator) -> str:
    return str(rng.choice(['single-line', 'double-side', 'mixed-offset']))


def _pick_offsets_for_pattern(rng: np.random.Generator, pattern: str, lateral_max: float):
    center_choices = [-0.6, 0.0, 0.6]
    if pattern == 'single-line':
        return [float(rng.choice(center_choices))]
    if pattern == 'double-side':
        return [-float(lateral_max), float(lateral_max)]
    mixed_choices = [
        [-float(lateral_max), 0.0],
        [0.0, float(lateral_max)],
        [-0.6, float(lateral_max)],
        [-float(lateral_max), 0.6],
    ]
    return list(mixed_choices[int(rng.integers(len(mixed_choices)))])


def _pick_centerline_learner(points, rng: np.random.Generator):
    learner_choices = [
        p for p in points
        if abs(float(p.get('lateral_offset', 0.0))) < 0.25
    ]
    if learner_choices:
        return learner_choices[int(rng.integers(len(learner_choices)))]
    return points[0]


def _make_spawn_entry(spawn, cl_len: int, *, car_idx: int, kind: str):
    cl_idx = int(spawn['cl_idx'])
    return {
        'kind': str(kind),
        'car_idx': int(car_idx),
        'id': int(spawn['id']),
        'x': float(spawn['x']),
        'y': float(spawn['y']),
        'z': float(spawn['z']),
        'cl_idx': cl_idx,
        'track_progress': float(cl_idx / cl_len) if cl_len else 0.0,
        'lateral_offset': float(spawn.get('lateral_offset', 0.0)),
        'lateral_offset_m': float(spawn.get('lateral_offset', 0.0)),
        'heading_rad': float(spawn.get('heading', 0.0)),
    }


def sample_static_obstacle_layout(seed: int, cfg: StaticObstacleLayoutConfig | None = None):
    cfg = cfg or StaticObstacleLayoutConfig()
    pool = _load_spawn_pool()
    points = pool['points']
    rows_by_cl = pool['rows_by_cl']
    centerline_row = pool['centerline_row']
    cl_len = len(pool['centerline'])
    longitudinal_spacing_m = float(pool['info'].get('longitudinal_spacing_m', 2.0) or 2.0)

    rng = np.random.default_rng(int(seed))

    learner = _pick_centerline_learner(points, rng)
    learner_cl = int(learner['cl_idx'])

    used_ids = {int(learner['id'])}
    obstacles = []
    obstacle_index = 0
    current_cl = _clamp_idx(
        learner_cl + int(round(float(rng.uniform(cfg.first_ahead_m_min, cfg.first_ahead_m_max)) / longitudinal_spacing_m)),
        cl_len,
    )
    band_index = 0

    while len(obstacles) < int(cfg.obstacle_count):
        pattern = _pick_pattern(rng)
        offsets = _pick_offsets_for_pattern(rng, pattern, float(cfg.lateral_offset_max_m))
        for target_offset in offsets[:2]:
            if len(obstacles) >= int(cfg.obstacle_count):
                break
            spawn = _nearest_spawn_by_target(
                rows_by_cl,
                centerline_row,
                points,
                cl_len,
                current_cl,
                target_offset,
            )
            if spawn is None or int(spawn['id']) in used_ids:
                continue
            used_ids.add(int(spawn['id']))
            obstacles.append({
                'kind': pattern,
                'band_index': int(band_index),
                'obstacle_index': int(obstacle_index),
                'car_idx': int(obstacle_index + 1),
                'id': int(spawn['id']),
                'x': float(spawn['x']),
                'y': float(spawn['y']),
                'z': float(spawn['z']),
                'cl_idx': int(spawn['cl_idx']),
                'track_progress': float(int(spawn['cl_idx']) / cl_len) if cl_len else 0.0,
                'lateral_offset': float(spawn.get('lateral_offset', 0.0)),
                'heading_rad': float(spawn.get('heading', 0.0)),
            })
            obstacle_index += 1
        current_cl = _clamp_idx(
            current_cl + int(round(float(rng.uniform(cfg.gap_m_min, cfg.gap_m_max)) / longitudinal_spacing_m)),
            cl_len,
        )
        band_index += 1

    return {
        'layout_seed': int(seed),
        'task_mode': 'static_obstacle_pass',
        'learner': {
            'car_idx': 0,
            'id': int(learner['id']),
            'x': float(learner['x']),
            'y': float(learner['y']),
            'z': float(learner['z']),
            'cl_idx': int(learner['cl_idx']),
            'track_progress': float(int(learner['cl_idx']) / cl_len) if cl_len else 0.0,
            'lateral_offset': float(learner.get('lateral_offset', 0.0)),
            'heading_rad': float(learner.get('heading', 0.0)),
        },
        'obstacles': obstacles,
    }


def sample_rolling_static_obstacle_layout(
        seed: int,
        cfg: RollingStaticObstacleLayoutConfig | None = None):
    cfg = cfg or RollingStaticObstacleLayoutConfig()
    pool = _load_spawn_pool()
    points = pool['points']
    rows_by_cl = pool['rows_by_cl']
    centerline_row = pool['centerline_row']
    cl_len = len(pool['centerline'])
    longitudinal_spacing_m = float(pool['info'].get('longitudinal_spacing_m', 2.0) or 2.0)

    rng = np.random.default_rng(int(seed))
    learner = _pick_centerline_learner(points, rng)
    learner_cl = int(learner['cl_idx'])
    learner_progress = float(learner_cl / cl_len) if cl_len else 0.0

    used_ids = {int(learner['id'])}
    obstacles = []
    current_total_m = float(rng.uniform(cfg.first_ahead_m_min, cfg.first_ahead_m_max))

    lane_choices = [-float(cfg.side_offset_m), 0.0, float(cfg.side_offset_m)]
    for obstacle_idx in range(int(cfg.obstacle_count)):
        target_idx = _clamp_idx(
            learner_cl + int(round(current_total_m / longitudinal_spacing_m)),
            cl_len,
        )
        target_offset = float(lane_choices[int(rng.integers(len(lane_choices)))])
        spawn = _nearest_spawn_by_target(
            rows_by_cl,
            centerline_row,
            points,
            cl_len,
            target_idx,
            target_offset,
        )
        if spawn is None:
            current_total_m += float(rng.uniform(cfg.gap_m_min, cfg.gap_m_max))
            continue
        if int(spawn['id']) in used_ids:
            alt_offsets = [0.0, -float(cfg.side_offset_m), float(cfg.side_offset_m)]
            for alt in alt_offsets:
                spawn = _nearest_spawn_by_target(
                    rows_by_cl,
                    centerline_row,
                    points,
                    cl_len,
                    target_idx,
                    alt,
                )
                if spawn is not None and int(spawn['id']) not in used_ids:
                    break
        if spawn is None or int(spawn['id']) in used_ids:
            current_total_m += float(rng.uniform(cfg.gap_m_min, cfg.gap_m_max))
            continue

        used_ids.add(int(spawn['id']))
        lane_offset = float(spawn.get('lateral_offset', 0.0))
        if lane_offset < -1e-6:
            lane_tag = 'left'
            suggested_side = 'right'
        elif lane_offset > 1e-6:
            lane_tag = 'right'
            suggested_side = 'left'
        else:
            lane_tag = 'center'
            suggested_side = 'right' if (obstacle_idx % 2 == 0) else 'left'

        item = _make_spawn_entry(
            spawn,
            cl_len,
            car_idx=obstacle_idx + 1,
            kind='rolling-static',
        )
        item['distance_ahead_m'] = float(current_total_m)
        item['target_total_progress_m'] = float(current_total_m)
        item['lane_tag'] = lane_tag
        item['suggested_evade_side'] = suggested_side
        item['respawn_count'] = 0
        obstacles.append(item)

        current_total_m += float(rng.uniform(cfg.gap_m_min, cfg.gap_m_max))

    return {
        'layout_seed': int(seed),
        'task_mode': 'rolling_static_obstacle_pass',
        'learner': {
            'car_idx': 0,
            'id': int(learner['id']),
            'x': float(learner['x']),
            'y': float(learner['y']),
            'z': float(learner['z']),
            'cl_idx': int(learner['cl_idx']),
            'track_progress': learner_progress,
            'lateral_offset': float(learner.get('lateral_offset', 0.0)),
            'lateral_offset_m': float(learner.get('lateral_offset', 0.0)),
            'heading_rad': float(learner.get('heading', 0.0)),
        },
        'obstacles': obstacles,
    }
