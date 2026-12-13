"""Pure geometry module for Sangam Track — no CARLA dependencies.

Extracted from racing_bev_renderer.py. Provides:
- SDF grid for wall proximity + off-course detection (O(1) lookup)
- Wall KDTrees for distance queries (legacy, kept for compatibility)
- Centerline progress tracking
- Heading error computation
- Curvature lookahead
- 60-point track lookahead feature (360 dims / 540 dims with 3D)
- Surface inclination (slope angle)
"""

import json
import math
import os
import threading
import time

import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_DATA_ROOT = os.path.join(_PROJECT_ROOT, 'data')
_TRACK_DIR = os.path.join(_DATA_ROOT, 'Sangam Track_MGeo_260223')
# Main route data: centerline + walls + drivable polygon all in one.
# Prefer the manual pit-zone rebuild for training, with legacy files as fallbacks.
_CANDIDATES = [
    os.path.join(_TRACK_DIR, 'sangam_pitzone_manual_mgeo.json'),
    os.path.join(_TRACK_DIR, 'sangam_track_mgeo.json'),       # legacy canonical
    os.path.join(_DATA_ROOT, 'sangam_track_mgeo.json'),        # legacy
    os.path.join(_DATA_ROOT, 'sangam_track_ai_data.json'),
]
# Override with env var MORAI_TRACK_DATA_PATH to switch tracks (e.g. Yongin v2).
_ENV_TRACK_PATH = os.environ.get('MORAI_TRACK_DATA_PATH', '').strip()
if _ENV_TRACK_PATH:
    DEFAULT_TRACK_DATA = _ENV_TRACK_PATH
else:
    DEFAULT_TRACK_DATA = next((p for p in _CANDIDATES if os.path.exists(p)),
                              _CANDIDATES[0])

_PITIN_CANDIDATES = [
    os.path.join(_TRACK_DIR, 'sangam_pitin_manual_mgeo.json'),
]
DEFAULT_PITIN_TRACK_DATA = next((p for p in _PITIN_CANDIDATES if os.path.exists(p)),
                                None)

_AUTO_PITIN = object()

# Legacy fallback: separate drivable polygon file (only used if mgeo lacks 'polygon' field).
_DRIVABLE_AREA_CANDIDATES = [
    os.path.join(_TRACK_DIR, 'road_mesh_out_line_260402_offset_0.4m.json'),
    os.path.join(_TRACK_DIR, 'road_mesh_out_line_260402_offset_0.4m_nofitin.json'),
    os.path.join(_TRACK_DIR, 'road_mesh_out_line.json'),
]
_DRIVABLE_AREA_PATH = next((p for p in _DRIVABLE_AREA_CANDIDATES if os.path.exists(p)),
                            _DRIVABLE_AREA_CANDIDATES[0])


class TrackGeometry:
    """Pure geometry operations for Sangam Track.

    Coordinates: MORAI MGeo (Y-north, Z-up).
    Track JSON uses a local frame; _COORD_OFFSET converts to MORAI runtime frame.
    """

    # Legacy offset for old sangam_track_ai_data.json format.
    # New sangam_track_mgeo.json uses MGeo coords directly (no offset).
    _LEGACY_COORD_OFFSET = np.array([901.729, -1085.015], dtype=np.float32)

    def __init__(self, track_data_path=None, drivable_area_path=None,
                 pitin_track_data_path=_AUTO_PITIN,
                 pitout_track_data_path=None):
        explicit_track_data_path = track_data_path is not None
        self._track_data_path = track_data_path or DEFAULT_TRACK_DATA
        self._drivable_area_path = drivable_area_path or _DRIVABLE_AREA_PATH
        if pitin_track_data_path is _AUTO_PITIN:
            self._pitin_track_data_path = (
                DEFAULT_PITIN_TRACK_DATA if not explicit_track_data_path else None
            )
        else:
            self._pitin_track_data_path = pitin_track_data_path
        self._pitout_track_data_path = pitout_track_data_path

        self._centerline = None       # (N, 2) float32
        self._left_wall = None        # (M, 2) float32
        self._right_wall = None       # (M, 2) float32
        self._centerline_3d = None    # (N, 3) float32 — x, y, z
        self._lookahead_centerline = None       # optional lookahead-only center
        self._lookahead_centerline_3d = None
        self._left_wall_3d = None     # (M, 3) float32 — x, y, z
        self._right_wall_3d = None    # (M, 3) float32 — x, y, z
        self._centerline_tree = None  # cKDTree
        self._lookahead_centerline_tree = None
        self._left_wall_tree = None   # cKDTree
        self._right_wall_tree = None  # cKDTree
        self._centerline_cumlen = None  # cumulative arc lengths
        self._lookahead_centerline_cumlen = None
        self._left_wall_aligned = None   # (N, 2) aligned to centerline
        self._right_wall_aligned = None  # (N, 2) aligned to centerline
        self._left_wall_aligned_3d = None   # (N, 3) aligned to centerline
        self._right_wall_aligned_3d = None  # (N, 3) aligned to centerline
        self._total_left_wall_aligned = None   # (N, 2), optional total-area rail
        self._total_right_wall_aligned = None  # (N, 2), optional total-area rail
        self._total_left_wall_aligned_3d = None
        self._total_right_wall_aligned_3d = None
        self._half_width = None       # (N,) half-width per centerline point
        self._spawn = None
        self._track_info = None

        # Off-course detection (drivable area polygon)
        self._drivable_poly = None      # Shapely Polygon (exterior+interior)
        self._drivable_prep = None      # PreparedGeometry for fast queries
        self._total_drivable_poly = None
        self._total_drivable_prep = None

        # SDF grid (built from drivable area polygon)
        self._sdf = None          # (ny, nx) float32 — signed distance field
        self._sdf_minx = 0.0
        self._sdf_miny = 0.0
        self._sdf_nx = 0
        self._sdf_ny = 0
        self._sdf_res = 0.5       # meters per cell
        self._total_sdf = None
        self._total_sdf_minx = 0.0
        self._total_sdf_miny = 0.0
        self._total_sdf_nx = 0
        self._total_sdf_ny = 0

        # Vehicle bounding box for SDF 8-point query
        # Origin = rear axle center (confirmed by measurement)
        # Front: wheelbase(2.35) + front_overhang(0.929) = 3.279m
        # Rear: rear_overhang(0.65)
        # Half-width: vehicle_width(1.703) / 2 = 0.852m
        _F = 2.35 + 0.929   # rear axle to front bumper
        _R = 0.65            # rear axle to rear bumper
        _HW = 1.703 / 2     # half-width
        _WB = 2.35           # rear axle to front axle
        self._bbox_local = np.array([
            [+_F, +_HW], [+_F, -_HW], [+_F, 0],     # front corners + center
            [-_R, +_HW], [-_R, -_HW], [-_R, 0],      # rear corners + center
            [0, +_HW], [0, -_HW],                     # mid sides
        ], dtype=np.float64)
        self._wheel_local = np.array([
            [_WB, +_HW], [_WB, -_HW],
            [0.0, +_HW], [0.0, -_HW],
        ], dtype=np.float64)

        self._track_json = None  # cached during _load(), reused by _load_drivable_area()
        self._pitin_track_json = None
        self._pitin_centerline = None
        self._pitin_left_wall = None
        self._pitin_right_wall = None
        self._pitin_centerline_3d = None
        self._pitin_left_wall_3d = None
        self._pitin_right_wall_3d = None
        self._pitin_centerline_tree = None
        self._pitin_left_wall_tree = None
        self._pitin_right_wall_tree = None
        self._pitin_centerline_cumlen = None
        self._pitin_left_wall_aligned = None
        self._pitin_right_wall_aligned = None
        self._pitin_left_wall_aligned_3d = None
        self._pitin_right_wall_aligned_3d = None
        self._pitin_half_width = None
        self._pitin_max_speed_kmh = None
        self._pitin_drivable_poly = None
        self._pitin_drivable_prep = None
        self._pitin_sdf = None
        self._pitin_sdf_minx = 0.0
        self._pitin_sdf_miny = 0.0
        self._pitin_sdf_nx = 0
        self._pitin_sdf_ny = 0
        self._pitin_transition_poly = None
        self._pitin_transition_sdf = None
        self._pitin_transition_sdf_minx = 0.0
        self._pitin_transition_sdf_miny = 0.0
        self._pitin_transition_sdf_nx = 0
        self._pitin_transition_sdf_ny = 0
        self._pitin_entry_main_idx = 0
        self._pitin_exit_main_idx = 0
        self._pitout_track_json = None
        self._pitout_centerline = None
        self._pitout_left_wall = None
        self._pitout_right_wall = None
        self._pitout_centerline_3d = None
        self._pitout_left_wall_3d = None
        self._pitout_right_wall_3d = None
        self._pitout_centerline_tree = None
        self._pitout_left_wall_tree = None
        self._pitout_right_wall_tree = None
        self._pitout_centerline_cumlen = None
        self._pitout_left_wall_aligned = None
        self._pitout_right_wall_aligned = None
        self._pitout_left_wall_aligned_3d = None
        self._pitout_right_wall_aligned_3d = None
        self._pitout_half_width = None
        self._pitout_max_speed_kmh = None
        self._pitout_drivable_poly = None
        self._pitout_drivable_prep = None
        self._pitout_sdf = None
        self._pitout_sdf_minx = 0.0
        self._pitout_sdf_miny = 0.0
        self._pitout_sdf_nx = 0
        self._pitout_sdf_ny = 0
        self._pitout_transition_poly = None
        self._pitout_transition_sdf = None
        self._pitout_transition_sdf_minx = 0.0
        self._pitout_transition_sdf_miny = 0.0
        self._pitout_transition_sdf_nx = 0
        self._pitout_transition_sdf_ny = 0
        self._pitout_entry_main_idx = 0
        self._pitout_exit_main_idx = 0

        self._load()
        self._load_pitin_route()
        self._load_pitout_route()
        self._load_drivable_area()
        self._track_json = None  # release after init
        self._pitin_track_json = None
        self._pitout_track_json = None
        self._build_sdf()
        self._build_total_area_sdf()
        self._build_pitin_sdf()
        self._build_pitin_transition_sdf()
        self._build_pitout_sdf()
        self._build_pitout_transition_sdf()

    def _load(self):
        """Load track data and build spatial indices."""
        with open(self._track_data_path, 'r') as f:
            data = json.load(f)
        self._track_json = data

        self._track_info = data.get('track_info', {})
        cl_type = self._track_info.get('centerline_type', '')

        # New MGeo format (geometric_center) uses MGeo coords directly.
        # Legacy format needs _LEGACY_COORD_OFFSET.
        if cl_type == 'geometric_center':
            offset = np.array([0.0, 0.0], dtype=np.float32)
            offset_3d = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            offset = self._LEGACY_COORD_OFFSET
            offset_3d = np.array([self._LEGACY_COORD_OFFSET[0],
                                  self._LEGACY_COORD_OFFSET[1], 0.0],
                                 dtype=np.float32)

        spawn_raw = data.get('spawn', {})
        self._spawn = dict(spawn_raw)
        if 'x' in self._spawn:
            self._spawn['x'] += float(offset[0])
        if 'y' in self._spawn:
            self._spawn['y'] += float(offset[1])

        # Centerline
        cl_raw = data.get('centerline', [])
        lookahead_cl_raw = data.get('lookahead_centerline') or cl_raw
        self._centerline = np.array(
            [[p['x'], p['y']] for p in cl_raw], dtype=np.float32
        ) + offset
        self._centerline_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in cl_raw],
            dtype=np.float32
        ) + offset_3d
        self._lookahead_centerline = np.array(
            [[p['x'], p['y']] for p in lookahead_cl_raw], dtype=np.float32
        ) + offset
        self._lookahead_centerline_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lookahead_cl_raw],
            dtype=np.float32
        ) + offset_3d

        # Walls. `walls` remains the visual/physical wall source used by
        # distance queries. `lookahead_walls`, when present, is a separate
        # centerline-aligned rail used only for GT Sophy lookahead features.
        walls = data.get('walls', {})
        lookahead_walls = data.get('lookahead_walls') or walls
        total_area_walls = data.get('total_area_walls') or {}
        lw_raw = walls.get('left', [])
        rw_raw = walls.get('right', [])
        lookahead_lw_raw = lookahead_walls.get('left', lw_raw)
        lookahead_rw_raw = lookahead_walls.get('right', rw_raw)
        total_lw_raw = total_area_walls.get('left', lookahead_lw_raw)
        total_rw_raw = total_area_walls.get('right', lookahead_rw_raw)
        self._left_wall = np.array(
            [[p['x'], p['y']] for p in lw_raw], dtype=np.float32
        ) + offset
        self._left_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lw_raw],
            dtype=np.float32
        ) + offset_3d
        self._right_wall = np.array(
            [[p['x'], p['y']] for p in rw_raw], dtype=np.float32
        ) + offset
        self._right_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in rw_raw],
            dtype=np.float32
        ) + offset_3d
        lookahead_left_wall = np.array(
            [[p['x'], p['y']] for p in lookahead_lw_raw], dtype=np.float32
        ) + offset
        lookahead_left_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lookahead_lw_raw],
            dtype=np.float32
        ) + offset_3d
        lookahead_right_wall = np.array(
            [[p['x'], p['y']] for p in lookahead_rw_raw], dtype=np.float32
        ) + offset
        lookahead_right_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lookahead_rw_raw],
            dtype=np.float32
        ) + offset_3d
        total_left_wall = np.array(
            [[p['x'], p['y']] for p in total_lw_raw], dtype=np.float32
        ) + offset
        total_left_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in total_lw_raw],
            dtype=np.float32
        ) + offset_3d
        total_right_wall = np.array(
            [[p['x'], p['y']] for p in total_rw_raw], dtype=np.float32
        ) + offset
        total_right_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in total_rw_raw],
            dtype=np.float32
        ) + offset_3d

        # Per-point half-width (new format only)
        hw_raw = data.get('lookahead_half_width_m') or data.get('half_width_m', [])
        if hw_raw:
            self._half_width = np.array(hw_raw, dtype=np.float32)

        # Per-point max speed (km/h) for variable speed control
        self._max_speed_kmh = None
        ms_raw = data.get('max_speed_kmh', [])
        if ms_raw:
            self._max_speed_kmh = np.array(ms_raw, dtype=np.float32)

        # KDTrees
        if len(self._centerline) > 0:
            self._centerline_tree = cKDTree(self._centerline)
        self._lookahead_centerline_tree = None
        if len(self._lookahead_centerline) > 0:
            self._lookahead_centerline_tree = cKDTree(self._lookahead_centerline)
        if len(self._left_wall) > 0:
            self._left_wall_tree = cKDTree(self._left_wall)
        if len(self._right_wall) > 0:
            self._right_wall_tree = cKDTree(self._right_wall)

        # Cumulative arc lengths
        if len(self._centerline) > 1:
            diffs = np.diff(self._centerline, axis=0)
            seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
            self._centerline_cumlen = np.zeros(len(self._centerline), dtype=np.float64)
            self._centerline_cumlen[1:] = np.cumsum(seg_lens)
        self._lookahead_centerline_cumlen = None
        if len(self._lookahead_centerline) > 1:
            diffs = np.diff(self._lookahead_centerline, axis=0)
            seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
            self._lookahead_centerline_cumlen = np.zeros(
                len(self._lookahead_centerline), dtype=np.float64)
            self._lookahead_centerline_cumlen[1:] = np.cumsum(seg_lens)

        # Pre-interpolate lookahead walls aligned to the lookahead centerline.
        if len(self._lookahead_centerline) > 1 and len(lookahead_left_wall) > 1:
            self._left_wall_aligned = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, lookahead_left_wall)
            self._left_wall_aligned_3d = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, lookahead_left_wall_3d,
                tree_pts=lookahead_left_wall)
        if len(self._lookahead_centerline) > 1 and len(lookahead_right_wall) > 1:
            self._right_wall_aligned = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, lookahead_right_wall)
            self._right_wall_aligned_3d = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, lookahead_right_wall_3d,
                tree_pts=lookahead_right_wall)
        if len(self._lookahead_centerline) > 1 and len(total_left_wall) > 1:
            self._total_left_wall_aligned = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, total_left_wall)
            self._total_left_wall_aligned_3d = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, total_left_wall_3d,
                tree_pts=total_left_wall)
        if len(self._lookahead_centerline) > 1 and len(total_right_wall) > 1:
            self._total_right_wall_aligned = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, total_right_wall)
            self._total_right_wall_aligned_3d = self._interpolate_wall_to_centerline(
                self._lookahead_centerline, total_right_wall_3d,
                tree_pts=total_right_wall)

    def _load_pitin_route(self):
        """Load the optional pit-in branch route.

        The training path mirrors map_tools/lookahead_viewer.html: main remains a
        closed-loop route, while pit-in is a separate open route selected only
        when the ego point is inside the pit-in corridor polygon.
        """
        path = self._pitin_track_data_path
        if not path or not os.path.exists(path):
            return
        with open(path, 'r') as f:
            data = json.load(f)
        self._pitin_track_json = data

        track_info = data.get('track_info', {})
        cl_type = track_info.get('centerline_type', '')
        if cl_type == 'geometric_center':
            offset = np.array([0.0, 0.0], dtype=np.float32)
            offset_3d = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            offset = self._LEGACY_COORD_OFFSET
            offset_3d = np.array([self._LEGACY_COORD_OFFSET[0],
                                  self._LEGACY_COORD_OFFSET[1], 0.0],
                                 dtype=np.float32)

        cl_raw = data.get('centerline', [])
        walls = data.get('walls', {})
        lw_raw = walls.get('left', [])
        rw_raw = walls.get('right', [])
        if len(cl_raw) < 2 or len(lw_raw) < 2 or len(rw_raw) < 2:
            return

        self._pitin_centerline = np.array(
            [[p['x'], p['y']] for p in cl_raw], dtype=np.float32
        ) + offset
        self._pitin_centerline_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in cl_raw],
            dtype=np.float32
        ) + offset_3d
        self._pitin_left_wall = np.array(
            [[p['x'], p['y']] for p in lw_raw], dtype=np.float32
        ) + offset
        self._pitin_left_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lw_raw],
            dtype=np.float32
        ) + offset_3d
        self._pitin_right_wall = np.array(
            [[p['x'], p['y']] for p in rw_raw], dtype=np.float32
        ) + offset
        self._pitin_right_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in rw_raw],
            dtype=np.float32
        ) + offset_3d

        self._pitin_centerline_tree = cKDTree(self._pitin_centerline)
        self._pitin_left_wall_tree = cKDTree(self._pitin_left_wall)
        self._pitin_right_wall_tree = cKDTree(self._pitin_right_wall)

        diffs = np.diff(self._pitin_centerline, axis=0)
        seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
        self._pitin_centerline_cumlen = np.zeros(
            len(self._pitin_centerline), dtype=np.float64)
        self._pitin_centerline_cumlen[1:] = np.cumsum(seg_lens)

        self._pitin_left_wall_aligned = self._interpolate_wall_to_centerline(
            self._pitin_centerline, self._pitin_left_wall)
        self._pitin_left_wall_aligned_3d = self._interpolate_wall_to_centerline(
            self._pitin_centerline, self._pitin_left_wall_3d,
            tree_pts=self._pitin_left_wall)
        self._pitin_right_wall_aligned = self._interpolate_wall_to_centerline(
            self._pitin_centerline, self._pitin_right_wall)
        self._pitin_right_wall_aligned_3d = self._interpolate_wall_to_centerline(
            self._pitin_centerline, self._pitin_right_wall_3d,
            tree_pts=self._pitin_right_wall)

        hw_raw = data.get('half_width_m', [])
        if hw_raw:
            self._pitin_half_width = np.array(hw_raw, dtype=np.float32)
        ms_raw = data.get('max_speed_kmh', [])
        if ms_raw:
            self._pitin_max_speed_kmh = np.array(ms_raw, dtype=np.float32)

        poly_data = data.get('polygon')
        if poly_data and poly_data.get('exterior'):
            exterior_pts = [(p[0], p[1]) for p in poly_data['exterior']]
            interior_rings = []
            for ring_raw in poly_data.get('interiors', []) or []:
                ring = [(p[0], p[1]) for p in ring_raw]
                if ring:
                    interior_rings.append(ring)
            self._pitin_drivable_poly = Polygon(exterior_pts, interior_rings)
            self._pitin_drivable_prep = prep(self._pitin_drivable_poly)

        if self._centerline_tree is not None:
            _, entry_idx = self._centerline_tree.query(self._pitin_centerline[0])
            _, exit_idx = self._centerline_tree.query(self._pitin_centerline[-1])
            self._pitin_entry_main_idx = int(entry_idx)
            self._pitin_exit_main_idx = int(exit_idx)
            self._build_pitin_transition_polygon()

    def _load_pitout_route(self):
        """Load the optional pit-out route used after pit-in."""
        path = self._pitout_track_data_path
        if not path or not os.path.exists(path):
            return
        with open(path, 'r') as f:
            data = json.load(f)
        self._pitout_track_json = data

        track_info = data.get('track_info', {})
        cl_type = track_info.get('centerline_type', '')
        if cl_type in (
                'geometric_center',
                'pitout_connected_lookahead',
                'pitin_connected_lookahead'):
            offset = np.array([0.0, 0.0], dtype=np.float32)
            offset_3d = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            offset = self._LEGACY_COORD_OFFSET
            offset_3d = np.array([self._LEGACY_COORD_OFFSET[0],
                                  self._LEGACY_COORD_OFFSET[1], 0.0],
                                 dtype=np.float32)

        cl_raw = data.get('centerline', [])
        walls = data.get('walls', {})
        lw_raw = walls.get('left', [])
        rw_raw = walls.get('right', [])
        if len(cl_raw) < 2 or len(lw_raw) < 2 or len(rw_raw) < 2:
            return

        self._pitout_centerline = np.array(
            [[p['x'], p['y']] for p in cl_raw], dtype=np.float32
        ) + offset
        self._pitout_centerline_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in cl_raw],
            dtype=np.float32
        ) + offset_3d
        self._pitout_left_wall = np.array(
            [[p['x'], p['y']] for p in lw_raw], dtype=np.float32
        ) + offset
        self._pitout_left_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in lw_raw],
            dtype=np.float32
        ) + offset_3d
        self._pitout_right_wall = np.array(
            [[p['x'], p['y']] for p in rw_raw], dtype=np.float32
        ) + offset
        self._pitout_right_wall_3d = np.array(
            [[p['x'], p['y'], p.get('z', 0.0)] for p in rw_raw],
            dtype=np.float32
        ) + offset_3d

        self._pitout_centerline_tree = cKDTree(self._pitout_centerline)
        self._pitout_left_wall_tree = cKDTree(self._pitout_left_wall)
        self._pitout_right_wall_tree = cKDTree(self._pitout_right_wall)

        diffs = np.diff(self._pitout_centerline, axis=0)
        seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
        self._pitout_centerline_cumlen = np.zeros(
            len(self._pitout_centerline), dtype=np.float64)
        self._pitout_centerline_cumlen[1:] = np.cumsum(seg_lens)

        self._pitout_left_wall_aligned = self._interpolate_wall_to_centerline(
            self._pitout_centerline, self._pitout_left_wall)
        self._pitout_left_wall_aligned_3d = self._interpolate_wall_to_centerline(
            self._pitout_centerline, self._pitout_left_wall_3d,
            tree_pts=self._pitout_left_wall)
        self._pitout_right_wall_aligned = self._interpolate_wall_to_centerline(
            self._pitout_centerline, self._pitout_right_wall)
        self._pitout_right_wall_aligned_3d = self._interpolate_wall_to_centerline(
            self._pitout_centerline, self._pitout_right_wall_3d,
            tree_pts=self._pitout_right_wall)

        hw_raw = data.get('half_width_m', [])
        if hw_raw:
            self._pitout_half_width = np.array(hw_raw, dtype=np.float32)
        ms_raw = data.get('max_speed_kmh', [])
        if ms_raw:
            self._pitout_max_speed_kmh = np.array(ms_raw, dtype=np.float32)

        poly_data = data.get('polygon')
        if poly_data and poly_data.get('exterior'):
            exterior_pts = [(p[0], p[1]) for p in poly_data['exterior']]
            interior_rings = []
            for ring_raw in poly_data.get('interiors', []) or []:
                ring = [(p[0], p[1]) for p in ring_raw]
                if ring:
                    interior_rings.append(ring)
            self._pitout_drivable_poly = Polygon(exterior_pts, interior_rings)
            self._pitout_drivable_prep = prep(self._pitout_drivable_poly)

        if self._centerline_tree is not None:
            _, entry_idx = self._centerline_tree.query(self._pitout_centerline[0])
            _, exit_idx = self._centerline_tree.query(self._pitout_centerline[-1])
            self._pitout_entry_main_idx = int(entry_idx)
            self._pitout_exit_main_idx = int(exit_idx)
            self._build_pitin_transition_polygon()
            self._build_pitout_transition_polygon()

    def _build_pitin_transition_polygon(self):
        """Small drivable bridge between the pit-in end cap and main track.

        The manual pit-in corridor and the main track polygon can touch only
        through a narrow/diagonal overlap near the merge. A short buffered
        connector prevents SDF cell gaps from terminating valid pit-out motion.
        """
        if (self._pitin_centerline is None or self._centerline is None
                or len(self._pitin_centerline) == 0
                or len(self._centerline) == 0):
            return

        pit_end = self._pitin_centerline[-1]
        if self._pitout_centerline is not None and len(self._pitout_centerline):
            target = self._pitout_centerline[0]
            target_half_width = (
                float(self._pitout_half_width[0])
                if self._pitout_half_width is not None and len(self._pitout_half_width)
                else 5.5
            )
        else:
            exit_idx = int(self._pitin_exit_main_idx)
            if exit_idx < 0 or exit_idx >= len(self._centerline):
                return
            target = self._centerline[exit_idx]
            target_half_width = (
                float(self._half_width[exit_idx])
                if self._half_width is not None and len(self._half_width)
                else 5.5
            )
        dist = float(np.linalg.norm(target - pit_end))
        if dist < 1e-3 or dist > 30.0:
            return

        widths = [5.5]
        if self._pitin_half_width is not None and len(self._pitin_half_width):
            widths.append(float(self._pitin_half_width[-1]) + 0.5)
        widths.append(target_half_width + 0.5)
        bridge_half_width = min(max(widths), 6.5)
        self._pitin_transition_poly = LineString([
            (float(pit_end[0]), float(pit_end[1])),
            (float(target[0]), float(target[1])),
        ]).buffer(bridge_half_width, cap_style=1, join_style=1)

    def _build_pitout_transition_polygon(self):
        """Small drivable bridge between pit-out end cap and main track."""
        if (self._pitout_centerline is None or self._centerline is None
                or len(self._pitout_centerline) == 0
                or len(self._centerline) == 0):
            return
        exit_idx = int(self._pitout_exit_main_idx)
        if exit_idx < 0 or exit_idx >= len(self._centerline):
            return

        pit_end = self._pitout_centerline[-1]
        main_exit = self._centerline[exit_idx]
        dist = float(np.linalg.norm(main_exit - pit_end))
        if dist < 1e-3 or dist > 40.0:
            return

        widths = [5.5]
        if self._pitout_half_width is not None and len(self._pitout_half_width):
            widths.append(float(self._pitout_half_width[-1]) + 0.5)
        if self._half_width is not None and len(self._half_width):
            widths.append(float(self._half_width[exit_idx]) + 0.5)
        bridge_half_width = min(max(widths), 7.0)
        self._pitout_transition_poly = LineString([
            (float(pit_end[0]), float(pit_end[1])),
            (float(main_exit[0]), float(main_exit[1])),
        ]).buffer(bridge_half_width, cap_style=1, join_style=1)

    def _load_drivable_area(self):
        """Load drivable area polygon for off-course detection.

        Prefers the 'polygon' field embedded in the mgeo track data file (built by
        tools/build_mgeo.py from the corrected + pit-aware mesh). Falls back to
        a separate road_mesh_out_line*.json file if the mgeo doesn't include polygon.
        """
        # Try embedded polygon first (use cached JSON from _load to avoid re-read)
        track = self._track_json
        total_poly = self._polygon_from_json((track or {}).get('total_area_polygon'))
        if total_poly is not None:
            self._total_drivable_poly = total_poly
            self._total_drivable_prep = prep(total_poly)

        poly_data = (track or {}).get('polygon')
        poly = self._polygon_from_json(poly_data)
        if poly is not None:
            self._drivable_poly = poly
            self._drivable_prep = prep(poly)
            return

        # Legacy fallback: load from separate road_mesh_out_line*.json
        if not os.path.exists(self._drivable_area_path):
            return
        with open(self._drivable_area_path, 'r') as f:
            mesh = json.load(f)
        if not mesh:
            return
        entry = mesh[0]
        exterior_pts = [(p[0], p[1]) for p in entry.get('points', [])]
        interior_rings = []
        for interior in entry.get('interiors', []):
            ring = [(p[0], p[1]) for p in interior.get('points', [])]
            if ring:
                interior_rings.append(ring)
        if exterior_pts:
            self._drivable_poly = Polygon(exterior_pts, interior_rings)
            self._drivable_prep = prep(self._drivable_poly)

    @staticmethod
    def _polygon_from_json(poly_data):
        if not poly_data or not poly_data.get('exterior'):
            return None
        exterior_pts = [(p[0], p[1]) for p in poly_data['exterior']]
        if len(exterior_pts) < 3:
            return None
        interior_rings = []
        for ring_raw in poly_data.get('interiors', []) or []:
            ring = [(p[0], p[1]) for p in ring_raw]
            if len(ring) >= 3:
                interior_rings.append(ring)
        return Polygon(exterior_pts, interior_rings)

    # Class-level SDF cache — built once per geometry key, shared across all
    # instances in the process. The old single-entry cache thrashed when
    # multiple tracks were constructed alternately.
    _sdf_cache = None
    _sdf_cache_params = None
    _sdf_cache_by_params = {}
    _sdf_cache_lock = threading.RLock()

    @staticmethod
    def _compute_sdf_grid(poly, nx, ny, minx, miny, res):
        xs = np.arange(nx) * res + minx + res / 2
        ys = np.arange(ny) * res + miny + res / 2
        grid_x, grid_y = np.meshgrid(xs, ys)
        grid_pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        inside = contains_xy(poly, grid_pts[:, 0], grid_pts[:, 1])

        boundary = poly.boundary
        if boundary.geom_type == 'MultiLineString':
            bcoords = np.vstack(
                [np.array(line.coords) for line in boundary.geoms])
        else:
            bcoords = np.array(boundary.coords)
        btree = cKDTree(bcoords)
        dists, _ = btree.query(grid_pts)

        return np.where(
            inside, dists, -dists
        ).reshape(ny, nx).astype(np.float32)

    @classmethod
    def _cached_sdf(cls, params):
        with cls._sdf_cache_lock:
            return cls._sdf_cache_by_params.get(params)

    @classmethod
    def _store_sdf(cls, params, sdf):
        with cls._sdf_cache_lock:
            cls._sdf_cache_by_params[params] = sdf
            # Keep legacy attributes populated for compatibility with any
            # external code that inspected them.
            cls._sdf_cache = sdf
            cls._sdf_cache_params = params

    def _build_sdf(self):
        """Build SDF grid from drivable area polygon.

        Positive = inside track (distance to boundary).
        Negative = outside track.
        Resolution 0.5m, O(1) lookup at runtime.
        Uses class-level cache — only built once across all instances.
        """
        if self._drivable_poly is None:
            return

        res = self._sdf_res
        pad = 5.0
        bounds = self._drivable_poly.bounds
        self._sdf_minx = bounds[0] - pad
        self._sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._sdf_nx = int(math.ceil((maxx - self._sdf_minx) / res))
        self._sdf_ny = int(math.ceil((maxy - self._sdf_miny) / res))
        params = (
            self._sdf_minx, self._sdf_miny, self._sdf_nx, self._sdf_ny,
            os.path.abspath(self._track_data_path),
            os.path.abspath(self._drivable_area_path),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._sdf = cached
            print(f'[TrackGeometry] SDF cached: {self._sdf_nx}x{self._sdf_ny}, '
                  f'{self._sdf.nbytes/1024/1024:.1f}MB', flush=True)
            return

        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._sdf = cached
                print(f'[TrackGeometry] SDF cached: {self._sdf_nx}x{self._sdf_ny}, '
                      f'{self._sdf.nbytes/1024/1024:.1f}MB', flush=True)
                return
            t0 = time.time()
            self._sdf = self._compute_sdf_grid(
                self._drivable_poly,
                self._sdf_nx,
                self._sdf_ny,
                self._sdf_minx,
                self._sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._sdf
            TrackGeometry._sdf_cache = self._sdf
            TrackGeometry._sdf_cache_params = params
        print(f'[TrackGeometry] SDF built: {self._sdf_nx}x{self._sdf_ny}, '
              f'{self._sdf.nbytes/1024/1024:.1f}MB, {time.time()-t0:.1f}s',
              flush=True)

    def _build_total_area_sdf(self):
        """Build SDF grid from optional total/recovery area polygon."""
        if self._total_drivable_poly is None:
            return

        res = self._sdf_res
        pad = 5.0
        bounds = self._total_drivable_poly.bounds
        self._total_sdf_minx = bounds[0] - pad
        self._total_sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._total_sdf_nx = int(math.ceil((maxx - self._total_sdf_minx) / res))
        self._total_sdf_ny = int(math.ceil((maxy - self._total_sdf_miny) / res))
        params = (
            'total_area',
            self._total_sdf_minx, self._total_sdf_miny,
            self._total_sdf_nx, self._total_sdf_ny,
            os.path.abspath(self._track_data_path),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._total_sdf = cached
            print(f'[TrackGeometry] total-area SDF cached: '
                  f'{self._total_sdf_nx}x{self._total_sdf_ny}, '
                  f'{self._total_sdf.nbytes/1024/1024:.1f}MB', flush=True)
            return

        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._total_sdf = cached
                print(f'[TrackGeometry] total-area SDF cached: '
                      f'{self._total_sdf_nx}x{self._total_sdf_ny}, '
                      f'{self._total_sdf.nbytes/1024/1024:.1f}MB', flush=True)
                return
            t0 = time.time()
            self._total_sdf = self._compute_sdf_grid(
                self._total_drivable_poly,
                self._total_sdf_nx,
                self._total_sdf_ny,
                self._total_sdf_minx,
                self._total_sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._total_sdf
        print(f'[TrackGeometry] total-area SDF built: '
              f'{self._total_sdf_nx}x{self._total_sdf_ny}, '
              f'{self._total_sdf.nbytes/1024/1024:.1f}MB, '
              f'{time.time()-t0:.1f}s', flush=True)

    def _build_pitin_sdf(self):
        """Build a small SDF grid for the optional pit-in corridor."""
        if self._pitin_drivable_poly is None:
            return

        res = self._sdf_res
        pad = 5.0
        bounds = self._pitin_drivable_poly.bounds
        self._pitin_sdf_minx = bounds[0] - pad
        self._pitin_sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._pitin_sdf_nx = int(math.ceil((maxx - self._pitin_sdf_minx) / res))
        self._pitin_sdf_ny = int(math.ceil((maxy - self._pitin_sdf_miny) / res))
        params = (
            'pitin',
            self._pitin_sdf_minx, self._pitin_sdf_miny,
            self._pitin_sdf_nx, self._pitin_sdf_ny,
            os.path.abspath(self._pitin_track_data_path or ''),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._pitin_sdf = cached
            return
        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._pitin_sdf = cached
                return
            self._pitin_sdf = self._compute_sdf_grid(
                self._pitin_drivable_poly,
                self._pitin_sdf_nx,
                self._pitin_sdf_ny,
                self._pitin_sdf_minx,
                self._pitin_sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._pitin_sdf

    def _build_pitin_transition_sdf(self):
        """Build SDF for the short pit-in to main-track merge connector."""
        if self._pitin_transition_poly is None:
            return

        res = self._sdf_res
        pad = 2.0
        bounds = self._pitin_transition_poly.bounds
        self._pitin_transition_sdf_minx = bounds[0] - pad
        self._pitin_transition_sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._pitin_transition_sdf_nx = int(
            math.ceil((maxx - self._pitin_transition_sdf_minx) / res))
        self._pitin_transition_sdf_ny = int(
            math.ceil((maxy - self._pitin_transition_sdf_miny) / res))
        params = (
            'pitin_transition',
            self._pitin_transition_sdf_minx,
            self._pitin_transition_sdf_miny,
            self._pitin_transition_sdf_nx,
            self._pitin_transition_sdf_ny,
            os.path.abspath(self._track_data_path),
            os.path.abspath(self._pitin_track_data_path or ''),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._pitin_transition_sdf = cached
            return
        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._pitin_transition_sdf = cached
                return
            self._pitin_transition_sdf = self._compute_sdf_grid(
                self._pitin_transition_poly,
                self._pitin_transition_sdf_nx,
                self._pitin_transition_sdf_ny,
                self._pitin_transition_sdf_minx,
                self._pitin_transition_sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._pitin_transition_sdf

    def _build_pitout_sdf(self):
        """Build a small SDF grid for the optional pit-out corridor."""
        if self._pitout_drivable_poly is None:
            return

        res = self._sdf_res
        pad = 5.0
        bounds = self._pitout_drivable_poly.bounds
        self._pitout_sdf_minx = bounds[0] - pad
        self._pitout_sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._pitout_sdf_nx = int(math.ceil((maxx - self._pitout_sdf_minx) / res))
        self._pitout_sdf_ny = int(math.ceil((maxy - self._pitout_sdf_miny) / res))
        params = (
            'pitout',
            self._pitout_sdf_minx, self._pitout_sdf_miny,
            self._pitout_sdf_nx, self._pitout_sdf_ny,
            os.path.abspath(self._pitout_track_data_path or ''),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._pitout_sdf = cached
            return
        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._pitout_sdf = cached
                return
            self._pitout_sdf = self._compute_sdf_grid(
                self._pitout_drivable_poly,
                self._pitout_sdf_nx,
                self._pitout_sdf_ny,
                self._pitout_sdf_minx,
                self._pitout_sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._pitout_sdf

    def _build_pitout_transition_sdf(self):
        """Build SDF for the short pit-out to main-track merge connector."""
        if self._pitout_transition_poly is None:
            return

        res = self._sdf_res
        pad = 2.0
        bounds = self._pitout_transition_poly.bounds
        self._pitout_transition_sdf_minx = bounds[0] - pad
        self._pitout_transition_sdf_miny = bounds[1] - pad
        maxx = bounds[2] + pad
        maxy = bounds[3] + pad
        self._pitout_transition_sdf_nx = int(
            math.ceil((maxx - self._pitout_transition_sdf_minx) / res))
        self._pitout_transition_sdf_ny = int(
            math.ceil((maxy - self._pitout_transition_sdf_miny) / res))
        params = (
            'pitout_transition',
            self._pitout_transition_sdf_minx,
            self._pitout_transition_sdf_miny,
            self._pitout_transition_sdf_nx,
            self._pitout_transition_sdf_ny,
            os.path.abspath(self._track_data_path),
            os.path.abspath(self._pitout_track_data_path or ''),
        )

        cached = TrackGeometry._cached_sdf(params)
        if cached is not None:
            self._pitout_transition_sdf = cached
            return
        with TrackGeometry._sdf_cache_lock:
            cached = TrackGeometry._sdf_cache_by_params.get(params)
            if cached is not None:
                self._pitout_transition_sdf = cached
                return
            self._pitout_transition_sdf = self._compute_sdf_grid(
                self._pitout_transition_poly,
                self._pitout_transition_sdf_nx,
                self._pitout_transition_sdf_ny,
                self._pitout_transition_sdf_minx,
                self._pitout_transition_sdf_miny,
                res,
            )
            TrackGeometry._sdf_cache_by_params[params] = self._pitout_transition_sdf

    @staticmethod
    def _query_sdf_grid(x, y, sdf, minx, miny, nx, ny, res):
        if sdf is None:
            return None
        ix = int((x - minx) / res)
        iy = int((y - miny) / res)
        if 0 <= ix < nx and 0 <= iy < ny:
            return float(sdf[iy, ix])
        return -999.0

    @staticmethod
    def _query_sdf_grid_batch(pts, sdf, minx, miny, nx, ny, res):
        if sdf is None:
            return None
        ix = ((pts[:, 0] - minx) / res).astype(int)
        iy = ((pts[:, 1] - miny) / res).astype(int)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        result = np.full(len(pts), -999.0, dtype=np.float32)
        result[valid] = sdf[iy[valid], ix[valid]]
        return result

    def _pitin_sdf_query(self, x, y):
        return self._query_sdf_grid(
            x, y, self._pitin_sdf, self._pitin_sdf_minx, self._pitin_sdf_miny,
            self._pitin_sdf_nx, self._pitin_sdf_ny, self._sdf_res)

    def _pitin_sdf_query_batch(self, pts):
        return self._query_sdf_grid_batch(
            pts, self._pitin_sdf, self._pitin_sdf_minx, self._pitin_sdf_miny,
            self._pitin_sdf_nx, self._pitin_sdf_ny, self._sdf_res)

    def _pitout_sdf_query(self, x, y):
        return self._query_sdf_grid(
            x, y, self._pitout_sdf, self._pitout_sdf_minx,
            self._pitout_sdf_miny, self._pitout_sdf_nx,
            self._pitout_sdf_ny, self._sdf_res)

    def _pitout_sdf_query_batch(self, pts):
        return self._query_sdf_grid_batch(
            pts, self._pitout_sdf, self._pitout_sdf_minx,
            self._pitout_sdf_miny, self._pitout_sdf_nx,
            self._pitout_sdf_ny, self._sdf_res)

    def _pitin_transition_sdf_query(self, x, y):
        return self._query_sdf_grid(
            x, y, self._pitin_transition_sdf,
            self._pitin_transition_sdf_minx, self._pitin_transition_sdf_miny,
            self._pitin_transition_sdf_nx, self._pitin_transition_sdf_ny,
            self._sdf_res)

    def _pitin_transition_sdf_query_batch(self, pts):
        return self._query_sdf_grid_batch(
            pts, self._pitin_transition_sdf,
            self._pitin_transition_sdf_minx, self._pitin_transition_sdf_miny,
            self._pitin_transition_sdf_nx, self._pitin_transition_sdf_ny,
            self._sdf_res)

    def _pitout_transition_sdf_query(self, x, y):
        return self._query_sdf_grid(
            x, y, self._pitout_transition_sdf,
            self._pitout_transition_sdf_minx, self._pitout_transition_sdf_miny,
            self._pitout_transition_sdf_nx, self._pitout_transition_sdf_ny,
            self._sdf_res)

    def _pitout_transition_sdf_query_batch(self, pts):
        return self._query_sdf_grid_batch(
            pts, self._pitout_transition_sdf,
            self._pitout_transition_sdf_minx, self._pitout_transition_sdf_miny,
            self._pitout_transition_sdf_nx, self._pitout_transition_sdf_ny,
            self._sdf_res)

    def _total_area_sdf_query_batch(self, pts):
        return self._query_sdf_grid_batch(
            pts, self._total_sdf, self._total_sdf_minx, self._total_sdf_miny,
            self._total_sdf_nx, self._total_sdf_ny, self._sdf_res)

    def _point_in_pitin_route(self, x, y):
        if self._pitin_drivable_prep is None:
            return False
        point = Point(x, y)
        if bool(self._pitin_drivable_prep.contains(point)):
            return True
        sdf = self._pitin_sdf_query(x, y)
        if sdf is not None and sdf >= -0.75:
            return True
        return bool(self._pitin_drivable_poly.covers(point))

    def _point_in_pitout_route(self, x, y):
        if self._pitout_drivable_prep is None:
            return False
        point = Point(x, y)
        if bool(self._pitout_drivable_prep.contains(point)):
            return True
        sdf = self._pitout_sdf_query(x, y)
        if sdf is not None and sdf >= -0.75:
            return True
        return bool(self._pitout_drivable_poly.covers(point))

    # ==================== SDF Queries ====================

    def sdf_query(self, x, y):
        """Single-point SDF query. Returns signed distance (positive=inside)."""
        main_sdf = self._query_sdf_grid(
            x, y, self._sdf, self._sdf_minx, self._sdf_miny,
            self._sdf_nx, self._sdf_ny, self._sdf_res)
        pitin_sdf = self._pitin_sdf_query(x, y)
        pitout_sdf = self._pitout_sdf_query(x, y)
        pitin_transition_sdf = self._pitin_transition_sdf_query(x, y)
        pitout_transition_sdf = self._pitout_transition_sdf_query(x, y)
        vals = [v for v in (
            main_sdf, pitin_sdf, pitout_sdf,
            pitin_transition_sdf, pitout_transition_sdf)
                if v is not None]
        if not vals:
            return 20.0
        return float(max(vals))

    def sdf_query_batch(self, pts):
        """Batch SDF query for (N,2) points. Returns (N,) signed distances."""
        main_sdf = self._query_sdf_grid_batch(
            pts, self._sdf, self._sdf_minx, self._sdf_miny,
            self._sdf_nx, self._sdf_ny, self._sdf_res)
        pitin_sdf = self._pitin_sdf_query_batch(pts)
        pitout_sdf = self._pitout_sdf_query_batch(pts)
        pitin_transition_sdf = self._pitin_transition_sdf_query_batch(pts)
        pitout_transition_sdf = self._pitout_transition_sdf_query_batch(pts)
        sdf_vals = [
            sdf for sdf in (
                main_sdf, pitin_sdf, pitout_sdf,
                pitin_transition_sdf, pitout_transition_sdf)
            if sdf is not None
        ]
        if not sdf_vals:
            return np.full(len(pts), 20.0, dtype=np.float32)
        out = sdf_vals[0]
        for sdf in sdf_vals[1:]:
            out = np.maximum(out, sdf)
        return out

    def total_area_sdf_query(self, x, y):
        """SDF against the optional total/recovery area.

        Falls back to the normal drivable-area SDF when no total-area polygon is
        present, preserving legacy track behavior.
        """
        if self._total_sdf is None:
            return self.sdf_query(x, y)
        total_sdf = self._query_sdf_grid(
            x, y, self._total_sdf, self._total_sdf_minx, self._total_sdf_miny,
            self._total_sdf_nx, self._total_sdf_ny, self._sdf_res)
        pitin_sdf = self._pitin_sdf_query(x, y)
        pitout_sdf = self._pitout_sdf_query(x, y)
        pitin_transition_sdf = self._pitin_transition_sdf_query(x, y)
        pitout_transition_sdf = self._pitout_transition_sdf_query(x, y)
        vals = [v for v in (
            total_sdf, pitin_sdf, pitout_sdf,
            pitin_transition_sdf, pitout_transition_sdf)
                if v is not None]
        if not vals:
            return 20.0
        return float(max(vals))

    def total_area_sdf_query_batch(self, pts):
        if self._total_sdf is None:
            return self.sdf_query_batch(pts)
        total_sdf = self._total_area_sdf_query_batch(pts)
        pitin_sdf = self._pitin_sdf_query_batch(pts)
        pitout_sdf = self._pitout_sdf_query_batch(pts)
        pitin_transition_sdf = self._pitin_transition_sdf_query_batch(pts)
        pitout_transition_sdf = self._pitout_transition_sdf_query_batch(pts)
        sdf_vals = [
            sdf for sdf in (
                total_sdf, pitin_sdf, pitout_sdf,
                pitin_transition_sdf, pitout_transition_sdf)
            if sdf is not None
        ]
        if not sdf_vals:
            return np.full(len(pts), 20.0, dtype=np.float32)
        out = sdf_vals[0]
        for sdf in sdf_vals[1:]:
            out = np.maximum(out, sdf)
        return out

    @property
    def has_total_area_polygon(self):
        return self._total_drivable_poly is not None

    def get_wall_sdf(self, x, y, yaw_deg):
        """SDF wall distance using 8-point vehicle bounding box.

        Returns min SDF value across all 8 corners.
        Positive = all corners inside track. Negative = at least one corner outside.
        """
        if self._sdf is None and self._pitin_sdf is None:
            return 20.0
        rad = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(rad), math.sin(rad)
        rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
        corners = (rot @ self._bbox_local.T).T + np.array([x, y])
        sdf_vals = self.sdf_query_batch(corners)
        return float(sdf_vals.min())

    def get_wall_sdf_swept(self, x0, y0, x1, y1, yaw_deg, step_m=0.3):
        """SDF wall distance with path interpolation between two positions.

        Checks 8-point bbox at current position + SDF along the path from
        (x0,y0) to (x1,y1) at step_m intervals. Returns min SDF across all.
        Prevents tunneling at high speed.
        """
        # Current position bbox check
        min_sdf = self.get_wall_sdf(x1, y1, yaw_deg)

        # Interpolate between previous and current position
        dx, dy = x1 - x0, y1 - y0
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < step_m:
            return min_sdf

        n_samples = int(dist / step_m)
        if n_samples < 1:
            return min_sdf

        pts = np.zeros((n_samples, 2), dtype=np.float64)
        for i in range(n_samples):
            t = (i + 1) / (n_samples + 1)
            pts[i, 0] = x0 + dx * t
            pts[i, 1] = y0 + dy * t

        path_sdf = self.sdf_query_batch(pts)
        path_min = float(path_sdf.min())
        return min(min_sdf, path_min)

    def _wheel_points(self, x, y, yaw_deg):
        rad = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(rad), math.sin(rad)
        rot = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
        return (rot @ self._wheel_local.T).T + np.array([x, y])

    def get_wheel_sdfs(self, x, y, yaw_deg):
        """Road-area SDF at four wheel centers: FL, FR, RL, RR."""
        return self.sdf_query_batch(self._wheel_points(x, y, yaw_deg))

    def get_total_area_wheel_sdfs(self, x, y, yaw_deg):
        """Total/recovery-area SDF at four wheel centers: FL, FR, RL, RR."""
        return self.total_area_sdf_query_batch(self._wheel_points(x, y, yaw_deg))

    # ==================== Off-Course / Wall Detection ====================

    def is_off_course(self, x, y):
        """Check if position is outside the drivable area.

        Uses SDF grid (negative = outside). Falls back to Shapely polygon,
        then half-width check.
        """
        if self._sdf is not None or self._pitin_sdf is not None:
            return self.sdf_query(x, y) <= 0
        if self._point_in_pitin_route(x, y):
            return False
        if self._drivable_prep is not None:
            return not self._drivable_prep.contains(Point(x, y))
        if self._centerline_tree is not None and self._half_width is not None:
            dist, idx = self._centerline_tree.query([x, y])
            idx = int(idx)
            if idx < len(self._half_width):
                return dist > self._half_width[idx]
        return False

    @staticmethod
    def _interpolate_wall_to_centerline(centerline, wall_pts, tree_pts=None):
        """Align wall points to a supplied centerline by nearest-neighbor lookup."""
        pts_for_tree = tree_pts if tree_pts is not None else wall_pts
        wall_tree = cKDTree(pts_for_tree)
        _, indices = wall_tree.query(centerline)
        return wall_pts[indices].astype(np.float32)

    def _interpolate_wall(self, wall_pts, tree_pts=None):
        """Align wall to centerline by nearest-neighbor lookup.

        If tree_pts is given, the KDTree is built from tree_pts (2D) while
        wall_pts (possibly 3D) is indexed by the resulting indices.
        """
        return self._interpolate_wall_to_centerline(
            self._centerline, wall_pts, tree_pts=tree_pts)

    @property
    def total_length(self):
        if self._centerline_cumlen is not None:
            return float(self._centerline_cumlen[-1])
        return 0.0

    @property
    def num_centerline_points(self):
        return len(self._centerline)

    @property
    def spawn_info(self):
        return self._spawn

    # ==================== Progress Tracking ====================

    def get_track_progress(self, x, y):
        """Simple nearest-point progress [0, 1]."""
        if self._point_in_pitin_route(x, y):
            progress, _ = self._get_pitin_mapped_progress(x, y)
            return progress
        if self._point_in_pitout_route(x, y):
            progress, _ = self._get_pitout_mapped_progress(x, y)
            return progress
        if self._centerline_tree is None:
            return 0.0
        _, idx = self._centerline_tree.query([x, y])
        return float(idx) / len(self._centerline)

    def get_track_progress_sequential(self, x, y, last_idx, window=30):
        """Sequential progress tracking (avoids aliasing on closed loop).

        Returns (progress, new_idx).
        """
        if self._point_in_pitin_route(x, y):
            return self._get_pitin_mapped_progress(x, y)
        if self._point_in_pitout_route(x, y):
            return self._get_pitout_mapped_progress(x, y)
        if self._centerline is None:
            return 0.0, 0

        n = len(self._centerline)
        pos = np.array([x, y])
        best_dist = float('inf')
        best_idx = last_idx

        for offset in range(-3, window + 1):
            idx = last_idx + offset
            if idx >= n:
                idx -= n
            if idx < 0:
                continue
            d = np.sqrt(np.sum((self._centerline[idx] - pos) ** 2))
            if d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx >= n:
            best_idx -= n
        progress = float(best_idx) / n
        return progress, int(best_idx)

    def _get_pitin_mapped_progress(self, x, y):
        """Map pit-in open-route progress onto the main loop index range."""
        if (self._pitin_centerline_tree is None or
                self._pitin_centerline_cumlen is None or
                self._centerline is None):
            return 0.0, 0
        _, pit_idx = self._pitin_centerline_tree.query([x, y])
        pit_idx = int(pit_idx)
        pit_total = float(self._pitin_centerline_cumlen[-1])
        if pit_total <= 1e-6:
            frac = 0.0
        else:
            frac = float(self._pitin_centerline_cumlen[pit_idx] / pit_total)

        n = len(self._centerline)
        entry = int(self._pitin_entry_main_idx) % n
        exit_ = int(self._pitin_exit_main_idx) % n
        span = exit_ - entry
        if span < 0:
            span += n
        mapped_idx = int(round(entry + frac * span)) % n
        return float(mapped_idx) / n, mapped_idx

    def _get_pitout_mapped_progress(self, x, y):
        """Map pit-out open-route progress onto the main loop index range."""
        if (self._pitout_centerline_tree is None or
                self._pitout_centerline_cumlen is None or
                self._centerline is None):
            return 0.0, 0
        _, pit_idx = self._pitout_centerline_tree.query([x, y])
        pit_idx = int(pit_idx)
        pit_total = float(self._pitout_centerline_cumlen[-1])
        if pit_total <= 1e-6:
            frac = 0.0
        else:
            frac = float(self._pitout_centerline_cumlen[pit_idx] / pit_total)

        n = len(self._centerline)
        entry = int(self._pitout_entry_main_idx) % n
        exit_ = int(self._pitout_exit_main_idx) % n
        span = exit_ - entry
        if span < 0:
            span += n
        mapped_idx = int(round(entry + frac * span)) % n
        return float(mapped_idx) / n, mapped_idx

    # ==================== Distance Queries ====================

    def get_wall_distances(self, x, y):
        """Returns (dist_left, dist_right) in meters."""
        if self._point_in_pitin_route(x, y):
            dist_left = 20.0
            dist_right = 20.0
            if self._pitin_left_wall_tree is not None:
                dl, _ = self._pitin_left_wall_tree.query([x, y])
                dist_left = float(dl)
            if self._pitin_right_wall_tree is not None:
                dr, _ = self._pitin_right_wall_tree.query([x, y])
                dist_right = float(dr)
            return dist_left, dist_right
        if self._point_in_pitout_route(x, y):
            dist_left = 20.0
            dist_right = 20.0
            if self._pitout_left_wall_tree is not None:
                dl, _ = self._pitout_left_wall_tree.query([x, y])
                dist_left = float(dl)
            if self._pitout_right_wall_tree is not None:
                dr, _ = self._pitout_right_wall_tree.query([x, y])
                dist_right = float(dr)
            return dist_left, dist_right
        dist_left = 20.0
        dist_right = 20.0
        if self._left_wall_tree is not None:
            dl, _ = self._left_wall_tree.query([x, y])
            dist_left = float(dl)
        if self._right_wall_tree is not None:
            dr, _ = self._right_wall_tree.query([x, y])
            dist_right = float(dr)
        return dist_left, dist_right

    def get_local_half_width(self, x, y):
        """Track half-width at nearest centerline point, clamped [2.0, 25.0].

        Uses pre-computed half_width array from track data (centerline-based).
        Falls back to (dist_left+dist_right)/2 if not available.
        """
        if self._point_in_pitin_route(x, y):
            if self._pitin_half_width is not None and self._pitin_centerline_tree is not None:
                _, idx = self._pitin_centerline_tree.query([x, y])
                return max(2.0, min(float(self._pitin_half_width[int(idx)]), 25.0))
            dl, dr = self.get_wall_distances(x, y)
            return max(2.0, min((dl + dr) / 2.0, 25.0))
        if self._point_in_pitout_route(x, y):
            if self._pitout_half_width is not None and self._pitout_centerline_tree is not None:
                _, idx = self._pitout_centerline_tree.query([x, y])
                return max(2.0, min(float(self._pitout_half_width[int(idx)]), 25.0))
            dl, dr = self.get_wall_distances(x, y)
            return max(2.0, min((dl + dr) / 2.0, 25.0))
        if self._half_width is not None and self._centerline_tree is not None:
            _, idx = self._centerline_tree.query([x, y])
            return max(2.0, min(float(self._half_width[int(idx)]), 25.0))
        dl, dr = self.get_wall_distances(x, y)
        return max(2.0, min((dl + dr) / 2.0, 25.0))

    def get_nearest_midline_point(self, x, y):
        """Returns (cx, cy, distance)."""
        if self._centerline_tree is None:
            return 0.0, 0.0, float('inf')
        dist, idx = self._centerline_tree.query([x, y])
        pt = self._centerline[int(idx)]
        return float(pt[0]), float(pt[1]), float(dist)

    # ==================== Direction & Heading ====================

    def get_track_direction(self, x, y):
        """Track tangent unit vector (dx, dy) at nearest centerline point."""
        if self._point_in_pitin_route(x, y):
            return self._get_direction_on_route(
                x, y, self._pitin_centerline, self._pitin_centerline_tree,
                closed_loop=False)
        if self._point_in_pitout_route(x, y):
            return self._get_direction_on_route(
                x, y, self._pitout_centerline, self._pitout_centerline_tree,
                closed_loop=False)
        if self._centerline_tree is None or len(self._centerline) < 2:
            return 1.0, 0.0
        _, idx = self._centerline_tree.query([x, y])
        idx = int(idx)
        next_idx = (idx + 1) % len(self._centerline)
        dx = float(self._centerline[next_idx, 0] - self._centerline[idx, 0])
        dy = float(self._centerline[next_idx, 1] - self._centerline[idx, 1])
        mag = math.sqrt(dx * dx + dy * dy)
        if mag < 1e-6:
            return 1.0, 0.0
        return dx / mag, dy / mag

    @staticmethod
    def _get_direction_on_route(x, y, centerline, tree, closed_loop=True):
        if tree is None or centerline is None or len(centerline) < 2:
            return 1.0, 0.0
        _, idx = tree.query([x, y])
        idx = int(idx)
        n = len(centerline)
        if closed_loop:
            next_idx = (idx + 1) % n
            prev_idx = idx
        elif idx >= n - 1:
            next_idx = idx
            prev_idx = idx - 1
        else:
            next_idx = idx + 1
            prev_idx = idx
        dx = float(centerline[next_idx, 0] - centerline[prev_idx, 0])
        dy = float(centerline[next_idx, 1] - centerline[prev_idx, 1])
        mag = math.sqrt(dx * dx + dy * dy)
        if mag < 1e-6:
            return 1.0, 0.0
        return dx / mag, dy / mag

    def get_signed_lateral_offset(self, x, y):
        """Signed lateral offset from centerline.
        Positive = right of track direction, Negative = left.
        """
        if self._point_in_pitin_route(x, y):
            return self._signed_lateral_offset_on_route(
                x, y, self._pitin_centerline, self._pitin_centerline_tree,
                closed_loop=False)
        if self._point_in_pitout_route(x, y):
            return self._signed_lateral_offset_on_route(
                x, y, self._pitout_centerline, self._pitout_centerline_tree,
                closed_loop=False)
        if self._centerline_tree is None or len(self._centerline) < 2:
            return 0.0
        dist, idx = self._centerline_tree.query([x, y])
        idx = int(idx)
        n = len(self._centerline)
        next_idx = (idx + 1) % n
        track_dx = self._centerline[next_idx, 0] - self._centerline[idx, 0]
        track_dy = self._centerline[next_idx, 1] - self._centerline[idx, 1]
        to_pos_x = x - self._centerline[idx, 0]
        to_pos_y = y - self._centerline[idx, 1]
        cross = track_dx * to_pos_y - track_dy * to_pos_x
        sign = 1.0 if cross >= 0 else -1.0
        return float(sign * dist)

    @staticmethod
    def _signed_lateral_offset_on_route(x, y, centerline, tree, closed_loop=True):
        if tree is None or centerline is None or len(centerline) < 2:
            return 0.0
        dist, idx = tree.query([x, y])
        idx = int(idx)
        n = len(centerline)
        if closed_loop:
            next_idx = (idx + 1) % n
            base_idx = idx
        elif idx >= n - 1:
            next_idx = idx
            base_idx = idx - 1
        else:
            next_idx = idx + 1
            base_idx = idx
        track_dx = centerline[next_idx, 0] - centerline[base_idx, 0]
        track_dy = centerline[next_idx, 1] - centerline[base_idx, 1]
        to_pos_x = x - centerline[base_idx, 0]
        to_pos_y = y - centerline[base_idx, 1]
        cross = track_dx * to_pos_y - track_dy * to_pos_x
        sign = 1.0 if cross >= 0 else -1.0
        return float(sign * dist)

    def half_width_at_index(self, idx):
        """Track half-width at a given centerline index."""
        if self._half_width is not None:
            idx = int(idx) % len(self._half_width)
            return float(self._half_width[idx])
        return 4.0  # fallback

    def find_idx_at_distance(self, start_idx, distance_m):
        """Public wrapper for _find_idx_at_distance."""
        return self._find_idx_at_distance(start_idx, distance_m)

    def nearest_centerline_idx(self, x, y):
        """Return nearest centerline index for a world position."""
        if self._centerline_tree is None:
            return 0
        _, idx = self._centerline_tree.query([x, y])
        return int(idx)

    def get_heading_error(self, x, y, yaw_deg):
        """Heading error in radians [-pi, pi]."""
        track_dx, track_dy = self.get_track_direction(x, y)
        track_yaw = math.atan2(track_dy, track_dx)
        veh_yaw = math.radians(yaw_deg)
        error = veh_yaw - track_yaw
        while error > math.pi:
            error -= 2 * math.pi
        while error < -math.pi:
            error += 2 * math.pi
        return error

    def get_heading_error_lookahead(self, x, y, yaw_deg, lookahead_m=10.0):
        """Heading error to track direction at lookahead_m ahead."""
        if self._centerline_tree is None or len(self._centerline) < 2:
            return 0.0
        _, idx = self._centerline_tree.query([x, y])
        idx = int(idx)
        ahead_idx = self._find_idx_at_distance(idx, lookahead_m)
        next_idx = (ahead_idx + 1) % len(self._centerline)
        dx = float(self._centerline[next_idx, 0] - self._centerline[ahead_idx, 0])
        dy = float(self._centerline[next_idx, 1] - self._centerline[ahead_idx, 1])
        mag = math.sqrt(dx * dx + dy * dy)
        if mag < 1e-6:
            return 0.0
        track_yaw = math.atan2(dy / mag, dx / mag)
        veh_yaw = math.radians(yaw_deg)
        error = veh_yaw - track_yaw
        while error > math.pi:
            error -= 2 * math.pi
        while error < -math.pi:
            error += 2 * math.pi
        return error

    # ==================== Curvature ====================

    def get_signed_curvature_at(self, idx):
        """Signed curvature at centerline index (Menger formula). 1/R in 1/m."""
        if self._centerline is None or len(self._centerline) < 3:
            return 0.0
        n = len(self._centerline)
        i0 = (idx - 1) % n
        i1 = idx % n
        i2 = (idx + 1) % n
        p0, p1, p2 = self._centerline[i0], self._centerline[i1], self._centerline[i2]
        d01 = p1 - p0
        d02 = p2 - p0
        cross = float(d01[0] * d02[1] - d01[1] * d02[0])
        a = float(np.sqrt(d01[0]**2 + d01[1]**2))
        b = float(np.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2))
        c = float(np.sqrt(d02[0]**2 + d02[1]**2))
        denom = a * b * c
        if denom < 1e-9:
            return 0.0
        return 2.0 * cross / denom

    def get_track_width_at(self, idx):
        """Full track width at centerline index."""
        if self._half_width is not None and len(self._half_width):
            return float(self._half_width[idx % len(self._half_width)] * 2.0)
        if self._left_wall_tree is None or self._right_wall_tree is None:
            return 12.0
        pt = self._centerline[idx % len(self._centerline)]
        dl, _ = self._left_wall_tree.query(pt)
        dr, _ = self._right_wall_tree.query(pt)
        return float(dl + dr)

    def get_curvature_lookahead(self, x, y, distances_m=(5, 15, 25, 50, 100, 150, 200)):
        """Signed curvature and track width at multiple distances ahead.

        Returns list of (kappa, width) tuples.
        """
        if self._centerline_tree is None:
            return [(0.0, 12.0)] * len(distances_m)
        _, start_idx = self._centerline_tree.query([x, y])
        start_idx = int(start_idx)
        result = []
        for d in distances_m:
            ahead_idx = self._find_idx_at_distance(start_idx, d)
            kappa = self.get_signed_curvature_at(ahead_idx)
            width = self.get_track_width_at(ahead_idx)
            result.append((kappa, width))
        return result

    # ==================== 60-Point Lookahead (360 dims) ====================

    @staticmethod
    def _lookahead_spacing(speed_ms, n_points):
        if speed_ms is not None and speed_ms > 0.5:
            total_dist = speed_ms * 6.0
            return max(total_dist / n_points, 0.5)
        return 5.0

    @staticmethod
    def _find_idx_at_distance_on_cumlen(cumlen, start_idx, distance_m,
                                        closed_loop=True):
        if cumlen is None:
            return start_idx
        n = len(cumlen)
        total_len = float(cumlen[-1])
        target_len = float(cumlen[int(start_idx)]) + float(distance_m)
        if closed_loop and total_len > 1e-6:
            target_len = target_len % total_len
        else:
            target_len = min(target_len, total_len)
        idx = int(np.searchsorted(cumlen, target_len))
        return min(idx, n - 1)

    def _pitin_route_ready(self):
        return (
            self._pitin_centerline_tree is not None and
            self._pitin_centerline_cumlen is not None and
            self._pitin_left_wall_aligned is not None and
            self._pitin_right_wall_aligned is not None and
            self._pitin_left_wall_aligned_3d is not None and
            self._pitin_right_wall_aligned_3d is not None
        )

    def _pitout_route_ready(self):
        return (
            self._pitout_centerline_tree is not None and
            self._pitout_centerline_cumlen is not None and
            self._pitout_left_wall_aligned is not None and
            self._pitout_right_wall_aligned is not None and
            self._pitout_left_wall_aligned_3d is not None and
            self._pitout_right_wall_aligned_3d is not None
        )

    def _sample_lookahead_route(self, distance_m, use_pitin, use_pitout,
                                pitin_start_idx=0, pitout_start_idx=0,
                                pitin_remaining=0.0, pitout_remaining=0.0):
        """Return (route_name, index) along pit-in -> pit-out -> main chain."""
        dist = float(distance_m)
        if use_pitin:
            if dist <= pitin_remaining:
                idx = self._find_idx_at_distance_on_cumlen(
                    self._pitin_centerline_cumlen, pitin_start_idx, dist,
                    closed_loop=False)
                return 'pitin', idx
            dist -= pitin_remaining
            if self._pitout_route_ready():
                pitout_total = float(self._pitout_centerline_cumlen[-1])
                if dist <= pitout_total:
                    idx = self._find_idx_at_distance_on_cumlen(
                        self._pitout_centerline_cumlen, 0, dist,
                        closed_loop=False)
                    return 'pitout', idx
                dist -= pitout_total
                idx = self._find_idx_at_distance_on_cumlen(
                    self._lookahead_centerline_cumlen,
                    int(self._pitout_exit_main_idx),
                    dist,
                    closed_loop=True)
                return 'main', idx
            idx = self._find_idx_at_distance_on_cumlen(
                self._lookahead_centerline_cumlen,
                int(self._pitin_exit_main_idx),
                dist,
                closed_loop=True)
            return 'main', idx

        if use_pitout:
            if dist <= pitout_remaining:
                idx = self._find_idx_at_distance_on_cumlen(
                    self._pitout_centerline_cumlen, pitout_start_idx, dist,
                    closed_loop=False)
                return 'pitout', idx
            dist -= pitout_remaining
            idx = self._find_idx_at_distance_on_cumlen(
                self._lookahead_centerline_cumlen,
                int(self._pitout_exit_main_idx),
                dist,
                closed_loop=True)
            return 'main', idx

        return None, None

    @staticmethod
    def _expand_total_rails_3d(center, road_left, road_right, extra_m=4.0):
        """Synthetic wider total rails for pit corridors.

        Pit-in/out corridor files only carry road rails. Expanding the rails
        keeps the 5-rail observation contract from collapsing total-area onto
        road-area while preserving the dedicated pit road as the inner rail.
        """
        center = np.asarray(center, dtype=np.float32)
        road_left = np.asarray(road_left, dtype=np.float32)
        road_right = np.asarray(road_right, dtype=np.float32)

        def _expand(road):
            out = np.array(road, copy=True)
            vec = road[:2] - center[:2]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-6:
                out[:2] = center[:2] + vec / norm * (norm + float(extra_m))
            return out

        return _expand(road_left), _expand(road_right)

    def get_track_lookahead_60(self, x, y, yaw_deg, speed_ms=None,
                               n_points=60):
        """GT Sophy 60-point track lookahead in car-relative frame.

        Returns 360 floats (raw ego-relative meters, no normalization):
        [center_x, center_y, left_x, left_y, right_x, right_y] × 60.

        Speed-proportional spacing (paper): covers ~6s of travel ahead.
        Fallback: 5m fixed spacing when speed unavailable.
        """
        spacing_m = self._lookahead_spacing(speed_ms, n_points)

        if (self._lookahead_centerline_tree is None or
                self._lookahead_centerline_cumlen is None or
                self._left_wall_aligned is None or
                self._right_wall_aligned is None):
            return np.zeros(n_points * 6, dtype=np.float32)

        use_pitin = self._point_in_pitin_route(x, y) and self._pitin_route_ready()
        use_pitout = (
            not use_pitin
            and self._point_in_pitout_route(x, y)
            and self._pitout_route_ready()
        )
        pitin_start_idx = 0
        pitout_start_idx = 0
        pitin_remaining = 0.0
        pitout_remaining = 0.0
        if use_pitin:
            _, pit_start_idx = self._pitin_centerline_tree.query([x, y])
            pitin_start_idx = int(pit_start_idx)
            pit_remaining = max(
                0.0,
                float(self._pitin_centerline_cumlen[-1]
                      - self._pitin_centerline_cumlen[pitin_start_idx]),
            )
            pitin_remaining = pit_remaining
        elif use_pitout:
            _, pit_start_idx = self._pitout_centerline_tree.query([x, y])
            pitout_start_idx = int(pit_start_idx)
            pitout_remaining = max(
                0.0,
                float(self._pitout_centerline_cumlen[-1]
                      - self._pitout_centerline_cumlen[pitout_start_idx]),
            )
        else:
            _, start_idx = self._lookahead_centerline_tree.query([x, y])
            start_idx = int(start_idx)

        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        result = np.zeros(n_points * 6, dtype=np.float32)

        for i in range(n_points):
            dist = (i + 1) * spacing_m
            route, idx = self._sample_lookahead_route(
                dist, use_pitin, use_pitout,
                pitin_start_idx=pitin_start_idx,
                pitout_start_idx=pitout_start_idx,
                pitin_remaining=pitin_remaining,
                pitout_remaining=pitout_remaining)
            if route == 'pitin':
                cx, cy = self._pitin_centerline[idx]
                lx, ly = self._pitin_left_wall_aligned[idx]
                rx, ry = self._pitin_right_wall_aligned[idx]
            elif route == 'pitout':
                cx, cy = self._pitout_centerline[idx]
                lx, ly = self._pitout_left_wall_aligned[idx]
                rx, ry = self._pitout_right_wall_aligned[idx]
            else:
                if route is None:
                    idx = self._find_idx_at_distance_on_cumlen(
                        self._lookahead_centerline_cumlen,
                        start_idx, dist, closed_loop=True)
                cx, cy = self._lookahead_centerline[idx]
                lx, ly = self._left_wall_aligned[idx]
                rx, ry = self._right_wall_aligned[idx]

            for j, (wx, wy) in enumerate([(cx, cy), (lx, ly), (rx, ry)]):
                dx = wx - x
                dy = wy - y
                rel_x = dx * cos_yaw + dy * sin_yaw
                rel_y = -dx * sin_yaw + dy * cos_yaw
                result[i * 6 + j * 2] = rel_x
                result[i * 6 + j * 2 + 1] = rel_y

        return result

    # ==================== 60-Point 3D Lookahead (540 dims) ====================

    def get_track_lookahead_60_3d(self, x, y, z, yaw_deg, speed_ms=None,
                                  n_points=60):
        """GT Sophy 60-point track lookahead with elevation in car-relative frame.

        Returns 540 floats (raw ego-relative meters, no normalization):
        [center_x, center_y, center_z, left_x, left_y, left_z,
         right_x, right_y, right_z] x 60.

        The x/y components are rotated into ego frame (same as 2D version).
        The z component is a simple difference (dz = world_z - ego_z), no rotation.
        """
        spacing_m = self._lookahead_spacing(speed_ms, n_points)

        if (self._lookahead_centerline_tree is None or
                self._lookahead_centerline_cumlen is None or
                self._left_wall_aligned_3d is None or
                self._right_wall_aligned_3d is None):
            return np.zeros(n_points * 9, dtype=np.float32)

        use_pitin = self._point_in_pitin_route(x, y) and self._pitin_route_ready()
        use_pitout = (
            not use_pitin
            and self._point_in_pitout_route(x, y)
            and self._pitout_route_ready()
        )
        pitin_start_idx = 0
        pitout_start_idx = 0
        pitin_remaining = 0.0
        pitout_remaining = 0.0
        if use_pitin:
            _, pit_start_idx = self._pitin_centerline_tree.query([x, y])
            pitin_start_idx = int(pit_start_idx)
            pit_remaining = max(
                0.0,
                float(self._pitin_centerline_cumlen[-1]
                      - self._pitin_centerline_cumlen[pitin_start_idx]),
            )
            pitin_remaining = pit_remaining
        elif use_pitout:
            _, pit_start_idx = self._pitout_centerline_tree.query([x, y])
            pitout_start_idx = int(pit_start_idx)
            pitout_remaining = max(
                0.0,
                float(self._pitout_centerline_cumlen[-1]
                      - self._pitout_centerline_cumlen[pitout_start_idx]),
            )
        else:
            _, start_idx = self._lookahead_centerline_tree.query([x, y])
            start_idx = int(start_idx)

        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        result = np.zeros(n_points * 9, dtype=np.float32)

        for i in range(n_points):
            dist = (i + 1) * spacing_m
            route, idx = self._sample_lookahead_route(
                dist, use_pitin, use_pitout,
                pitin_start_idx=pitin_start_idx,
                pitout_start_idx=pitout_start_idx,
                pitin_remaining=pitin_remaining,
                pitout_remaining=pitout_remaining)
            if route == 'pitin':
                cx, cy, cz = self._pitin_centerline_3d[idx]
                lx, ly, lz = self._pitin_left_wall_aligned_3d[idx]
                rx, ry, rz = self._pitin_right_wall_aligned_3d[idx]
            elif route == 'pitout':
                cx, cy, cz = self._pitout_centerline_3d[idx]
                lx, ly, lz = self._pitout_left_wall_aligned_3d[idx]
                rx, ry, rz = self._pitout_right_wall_aligned_3d[idx]
            else:
                if route is None:
                    idx = self._find_idx_at_distance_on_cumlen(
                        self._lookahead_centerline_cumlen,
                        start_idx, dist, closed_loop=True)
                cx, cy, cz = self._lookahead_centerline_3d[idx]
                lx, ly, lz = self._left_wall_aligned_3d[idx]
                rx, ry, rz = self._right_wall_aligned_3d[idx]

            for j, (wx, wy, wz) in enumerate([(cx, cy, cz),
                                                (lx, ly, lz),
                                                (rx, ry, rz)]):
                dx = wx - x
                dy = wy - y
                dz = wz - z
                rel_x = dx * cos_yaw + dy * sin_yaw
                rel_y = -dx * sin_yaw + dy * cos_yaw
                result[i * 9 + j * 3] = rel_x
                result[i * 9 + j * 3 + 1] = rel_y
                result[i * 9 + j * 3 + 2] = dz

        return result

    # =========== 60-Point 5-Rail 3D Lookahead (900 dims) ===========

    def get_track_lookahead_60_5rail_3d(self, x, y, z, yaw_deg, speed_ms=None,
                                        n_points=60):
        """60-point 3D lookahead with total-area and road-area rails.

        Returns 900 floats (raw ego-relative meters, no normalization):
        [total_left, road_left, center, road_right, total_right] x 60,
        each rail encoded as x/y/z in ego frame.

        If an MGeo does not provide ``total_area_walls``, the total rails
        intentionally fall back to the road rails so legacy maps still produce
        a valid 5-rail tensor.
        """
        spacing_m = self._lookahead_spacing(speed_ms, n_points)

        if (self._lookahead_centerline_tree is None or
                self._lookahead_centerline_cumlen is None or
                self._left_wall_aligned_3d is None or
                self._right_wall_aligned_3d is None):
            return np.zeros(n_points * 15, dtype=np.float32)

        use_pitin = self._point_in_pitin_route(x, y) and self._pitin_route_ready()
        use_pitout = (
            not use_pitin
            and self._point_in_pitout_route(x, y)
            and self._pitout_route_ready()
        )
        pitin_start_idx = 0
        pitout_start_idx = 0
        pitin_remaining = 0.0
        pitout_remaining = 0.0
        if use_pitin:
            _, pit_start_idx = self._pitin_centerline_tree.query([x, y])
            pitin_start_idx = int(pit_start_idx)
            pit_remaining = max(
                0.0,
                float(self._pitin_centerline_cumlen[-1]
                      - self._pitin_centerline_cumlen[pitin_start_idx]),
            )
            pitin_remaining = pit_remaining
        elif use_pitout:
            _, pit_start_idx = self._pitout_centerline_tree.query([x, y])
            pitout_start_idx = int(pit_start_idx)
            pitout_remaining = max(
                0.0,
                float(self._pitout_centerline_cumlen[-1]
                      - self._pitout_centerline_cumlen[pitout_start_idx]),
            )
        else:
            _, start_idx = self._lookahead_centerline_tree.query([x, y])
            start_idx = int(start_idx)

        yaw_rad = math.radians(yaw_deg)
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)

        result = np.zeros(n_points * 15, dtype=np.float32)

        for i in range(n_points):
            dist = (i + 1) * spacing_m
            route, idx = self._sample_lookahead_route(
                dist, use_pitin, use_pitout,
                pitin_start_idx=pitin_start_idx,
                pitout_start_idx=pitout_start_idx,
                pitin_remaining=pitin_remaining,
                pitout_remaining=pitout_remaining)
            if route == 'pitin':
                center = self._pitin_centerline_3d[idx]
                road_left = self._pitin_left_wall_aligned_3d[idx]
                road_right = self._pitin_right_wall_aligned_3d[idx]
                total_left, total_right = self._expand_total_rails_3d(
                    center, road_left, road_right)
            elif route == 'pitout':
                center = self._pitout_centerline_3d[idx]
                road_left = self._pitout_left_wall_aligned_3d[idx]
                road_right = self._pitout_right_wall_aligned_3d[idx]
                total_left, total_right = self._expand_total_rails_3d(
                    center, road_left, road_right)
            else:
                if route is None:
                    idx = self._find_idx_at_distance_on_cumlen(
                        self._lookahead_centerline_cumlen,
                        start_idx, dist, closed_loop=True)
                center = self._lookahead_centerline_3d[idx]
                road_left = self._left_wall_aligned_3d[idx]
                road_right = self._right_wall_aligned_3d[idx]
                total_left = (
                    self._total_left_wall_aligned_3d[idx]
                    if self._total_left_wall_aligned_3d is not None
                    else road_left
                )
                total_right = (
                    self._total_right_wall_aligned_3d[idx]
                    if self._total_right_wall_aligned_3d is not None
                    else road_right
                )

            rails = (total_left, road_left, center, road_right, total_right)
            for j, (wx, wy, wz) in enumerate(rails):
                dx = wx - x
                dy = wy - y
                dz = wz - z
                rel_x = dx * cos_yaw + dy * sin_yaw
                rel_y = -dx * sin_yaw + dy * cos_yaw
                result[i * 15 + j * 3] = rel_x
                result[i * 15 + j * 3 + 1] = rel_y
                result[i * 15 + j * 3 + 2] = dz

        return result

    # ==================== Surface Inclination ====================

    def get_surface_inclination(self, x, y):
        """Track slope angle at nearest centerline point.

        Computes atan2(dz, horizontal_distance) between consecutive centerline
        points. Returns slope angle in radians (positive = uphill, negative =
        downhill in the track-forward direction).
        """
        if self._point_in_pitin_route(x, y) and self._pitin_centerline_3d is not None:
            return self._surface_inclination_on_route(
                x, y, self._pitin_centerline_3d, self._pitin_centerline_tree,
                closed_loop=False)
        if self._point_in_pitout_route(x, y) and self._pitout_centerline_3d is not None:
            return self._surface_inclination_on_route(
                x, y, self._pitout_centerline_3d, self._pitout_centerline_tree,
                closed_loop=False)
        if (self._centerline_tree is None or self._centerline_3d is None
                or len(self._centerline_3d) < 2):
            return 0.0
        return self._surface_inclination_on_route(
            x, y, self._centerline_3d, self._centerline_tree, closed_loop=True)

    @staticmethod
    def _surface_inclination_on_route(x, y, centerline_3d, tree,
                                      closed_loop=True):
        if tree is None or centerline_3d is None or len(centerline_3d) < 2:
            return 0.0
        _, idx = tree.query([x, y])
        idx = int(idx)
        n = len(centerline_3d)
        if closed_loop:
            next_idx = (idx + 1) % n
            base_idx = idx
        elif idx >= n - 1:
            next_idx = idx
            base_idx = idx - 1
        else:
            next_idx = idx + 1
            base_idx = idx
        p0 = centerline_3d[base_idx]
        p1 = centerline_3d[next_idx]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        dz = float(p1[2] - p0[2])
        horiz = math.sqrt(dx * dx + dy * dy)
        return math.atan2(dz, horiz)

    # ==================== Speed Queries ====================

    def get_target_speed_kmh(self, idx, ratio=0.5):
        """Target speed at centerline index (max_speed × ratio).

        Returns ratio of max_speed_kmh for the given centerline index.
        Fallback: 50 km/h if max_speed data unavailable.
        """
        if self._max_speed_kmh is not None:
            idx = int(idx) % len(self._max_speed_kmh)
            return float(self._max_speed_kmh[idx]) * ratio
        return 50.0

    # ==================== Internal Helpers ====================

    def _find_idx_at_distance(self, start_idx, distance_m):
        """Walk along centerline to find index at given arc distance ahead."""
        return self._find_idx_at_distance_on_cumlen(
            self._centerline_cumlen, start_idx, distance_m, closed_loop=True)
