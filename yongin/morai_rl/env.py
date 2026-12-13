"""MORAI Racing Environment - Gymnasium wrapper for GT-Sophy QR-SAC.

Uses fstep (Fixed Step) protocol for synchronous frame-by-frame control.
Drop-in replacement for CarlaRacingNumeric.

Architecture:
  Learning Server (Linux)                 Simulator Server (Windows)
  UDP ManualControl    ????????????????  fstep+1+car (control input)
  TCP fstep Step/Save  ????????????????  fstep port   (frame advance)
  UDP VehicleInfo      ?먥??????????????   veh_info port (state output)
"""

import json
import math
import os
import random
import socket
import struct
import time

from morai_rl.ghost import GhostState, GHOST_OBS_DIM, configure_disk_cache as _configure_ghost_disk_cache
from morai_rl.multi_ghost import (
    MultiGhostState, build_realcar_ghost_obs, _wrap_to_half_static,
)
from morai_rl.features import (
    collapse_multighost_obs_to_single_slot,
    MULTIGHOST_OBS_DIM,
    MULTIGHOST_FULL_OBS_DIM,
    MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
    MULTIGHOST_N_SLOTS,
    SINGLE_GHOST_FULL_OBS_DIM,
    SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
    apply_multighost_obs_dim_mask,
)

# One-shot module flag - disk cache is process-global so we configure once
# regardless of how many env instances spin up.
_ghost_disk_cache_configured = False

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from morai_rl.transport import (
    VehicleInfoReceiver, CollisionEventReceiver,
    ManualControlSender, NativeControlHub, NativeFstepClient,
    NativeManualControlSender, NativeTransformControlSender,
    TransformControlSender, FstepClient
)
from morai_rl.camera_udp import MultiCameraUdpReceiver
from morai_rl.track_geometry import TrackGeometry
from morai_rl.features import (
    FeatureBuilder,
    FREESPACE_OBS_DIM,
    MC4_PHASE1_OBS_DIM,
    MC7_DIRECT_OBS_DIM,
    MC7_DIRECT657_OBS_DIM,
    MC7_DIRECT675_OBS_DIM,
    MC7_PHASE1_OBS_DIM,
    MULTICAR_OBS_DIM,
    OBS_DIM_LOOKAHEAD5,
)
from morai_rl.reward import RewardComputer
from morai_rl.static_obstacle_layout import (
    RollingStaticObstacleLayoutConfig,
    StaticObstacleLayoutConfig,
    sample_rolling_static_obstacle_layout,
    sample_static_obstacle_layout,
)
from morai_rl.viewer_spawn import sample_viewer_scene_targets
# Scenario and time-mode codes of the MORAI SIM native control protocol.
# The standalone native control client is not part of this public release.
SCENARIO_PLAY = 1
SCENARIO_STOP = 3
TIME_MODE_FIXED = 2
TIME_MODE_FIXED_STEP = 3  # legacy pre-v2.1 value

_REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
_MC7_PHASE1_SPAWN64_PATH = os.path.join(_REPO_ROOT, 'data', 'mc7_phase1_spawn64.json')
_MC7_PHASE1_SPAWN64_CACHE = None
_MC7_OPPONENTS_SPAWN64_PATH = os.path.join(_REPO_ROOT, 'data', 'mc7_opponents_spawn64.json')
_MC7_OPPONENTS_SPAWN64_CACHE = None
_MC7_OPPONENTS_UNIFORM_SPAWN64_PATH = os.path.join(
    _REPO_ROOT, 'data', 'mc7_opponents_uniform_spawn64.json')
_MC7_OPPONENTS_UNIFORM_SPAWN64_CACHE = None
_SANGAM_MANUAL_SPAWN20_PATH = os.path.join(
    _REPO_ROOT, 'configs', 'spawn_pools', 'sangam_manual_spawn_20.json')
_SANGAM_MANUAL_SPAWN20_CACHE = None
_MANUAL_SPAWN_CACHE = {}


def _wrap_to_half(delta, length):
    """Wrap delta to [-length/2, length/2]."""
    half = length * 0.5
    while delta > half:
        delta -= length
    while delta < -half:
        delta += length
    return delta


def _load_mc7_phase1_spawn64():
    global _MC7_PHASE1_SPAWN64_CACHE
    if _MC7_PHASE1_SPAWN64_CACHE is None:
        with open(_MC7_PHASE1_SPAWN64_PATH, 'r', encoding='utf-8') as f:
            _MC7_PHASE1_SPAWN64_CACHE = json.load(f)
    return _MC7_PHASE1_SPAWN64_CACHE


def _load_mc7_opponents_spawn64():
    global _MC7_OPPONENTS_SPAWN64_CACHE
    if _MC7_OPPONENTS_SPAWN64_CACHE is None:
        with open(_MC7_OPPONENTS_SPAWN64_PATH, 'r', encoding='utf-8') as f:
            _MC7_OPPONENTS_SPAWN64_CACHE = json.load(f)
    return _MC7_OPPONENTS_SPAWN64_CACHE


def _load_mc7_opponents_uniform_spawn64():
    global _MC7_OPPONENTS_UNIFORM_SPAWN64_CACHE
    if _MC7_OPPONENTS_UNIFORM_SPAWN64_CACHE is None:
        with open(_MC7_OPPONENTS_UNIFORM_SPAWN64_PATH, 'r', encoding='utf-8') as f:
            _MC7_OPPONENTS_UNIFORM_SPAWN64_CACHE = json.load(f)
    return _MC7_OPPONENTS_UNIFORM_SPAWN64_CACHE


def _resolve_repo_path(path):
    if not path:
        return ''
    if os.path.isabs(path):
        return path
    return os.path.join(_REPO_ROOT, path)


def _load_manual_spawn_points(path=None):
    spawn_path = _resolve_repo_path(path or _SANGAM_MANUAL_SPAWN20_PATH)
    if spawn_path not in _MANUAL_SPAWN_CACHE:
        with open(spawn_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        points = data.get('points', [])
        if not isinstance(points, list) or not points:
            raise RuntimeError(
                f'No manual spawn points found in {spawn_path}')
        _MANUAL_SPAWN_CACHE[spawn_path] = points
    return _MANUAL_SPAWN_CACHE[spawn_path]


def _load_sangam_manual_spawn20():
    global _SANGAM_MANUAL_SPAWN20_CACHE
    if _SANGAM_MANUAL_SPAWN20_CACHE is None:
        _SANGAM_MANUAL_SPAWN20_CACHE = _load_manual_spawn_points(
            _SANGAM_MANUAL_SPAWN20_PATH)
    return _SANGAM_MANUAL_SPAWN20_CACHE

class HarnessResetClient:
    """Lightweight TCP client for sending reset_instance to harness_server."""

    def __init__(self, host, port=7000, timeout=30,
                 native_ctrl_port=None, suite_path=None, sim_fps=None,
                 scenario_name=''):
        self._host = host
        self._port = port
        self._timeout = timeout
        self._native_ctrl_port = (
            int(native_ctrl_port) if native_ctrl_port is not None else None)
        self._suite_path = str(suite_path).strip() if suite_path else ''
        self._sim_fps = float(sim_fps) if sim_fps else None
        self._scenario_name = str(scenario_name or '')

    def _native_reset_instance(self):
        if self._native_ctrl_port is None:
            return False
        hub = None
        try:
            hub = NativeControlHub(
                host=self._host,
                port=self._native_ctrl_port,
                timeout=self._timeout,
            )
            hub.connect()

            def _pack_str(text):
                data = str(text or '').encode('utf-8')
                return struct.pack('<I', len(data)) + data

            def _parse_result(payload):
                if len(payload) < 8:
                    return None
                result_code, detail_code = struct.unpack_from('<II', payload, 0)
                return {'result_code': result_code, 'detail_code': detail_code}

            try:
                _, payload = hub.request(
                    0x1505,
                    struct.pack('<I', SCENARIO_STOP) + _pack_str(self._scenario_name),
                )
                _parse_result(payload)
                time.sleep(0.2)
            except Exception:
                pass

            if self._suite_path:
                _, payload = hub.request(0x1402, _pack_str(self._suite_path))
                resp = _parse_result(payload)
                if not resp or resp.get('result_code') != 0:
                    return False
                time.sleep(0.5)

            if self._sim_fps and self._sim_fps > 0:
                fixed_delta_ms = 1000.0 / float(self._sim_fps)
                protocol = None
                try:
                    _, status_payload = hub.request(0x1101)
                    if len(status_payload) >= 48:
                        protocol = 'v2.1'
                    elif len(status_payload) >= 40:
                        protocol = 'legacy'
                except Exception:
                    protocol = None
                if protocol == 'legacy':
                    set_mode_payload = struct.pack(
                        '<Iff', TIME_MODE_FIXED_STEP, fixed_delta_ms, 1.0)
                else:
                    set_mode_payload = struct.pack(
                        '<iiiii',
                        TIME_MODE_FIXED,
                        max(1, int(round(1000.0 / fixed_delta_ms))),
                        10,
                        1,
                        1,
                    )
                _, payload = hub.request(
                    0x1102,
                    set_mode_payload,
                )
                resp = None
                if len(payload) >= 8:
                    result_code, detail_code = struct.unpack_from('<II', payload, 0)
                    resp = {
                        'result_code': result_code,
                        'detail_code': detail_code,
                    }
                if protocol is None and (not resp or resp.get('result_code') != 0):
                    _, payload = hub.request(
                        0x1102,
                        struct.pack('<Iff', TIME_MODE_FIXED_STEP, fixed_delta_ms, 1.0),
                    )
                    if len(payload) >= 8:
                        result_code, detail_code = struct.unpack_from('<II', payload, 0)
                        resp = {
                            'result_code': result_code,
                            'detail_code': detail_code,
                        }
                if not resp or resp.get('result_code') != 0:
                    return False
                time.sleep(0.1)

            _, payload = hub.request(
                0x1505,
                struct.pack('<I', SCENARIO_PLAY) + _pack_str(self._scenario_name),
            )
            resp = _parse_result(payload)
            if not resp or resp.get('result_code') != 0:
                return False

            deadline = time.time() + 5.0
            while time.time() < deadline:
                _, payload = hub.request(0x1504, b'')
                status = None
                if len(payload) >= 12:
                    result_code, detail_code, state = struct.unpack('<III', payload[:12])
                    status = {
                        'result_code': result_code,
                        'detail_code': detail_code,
                        'state': state,
                    }
                if status and status.get('state') == SCENARIO_PLAY:
                    return True
                time.sleep(0.1)
            return True
        except Exception as e:
            print(f'[NativeReset] {self._host}:{self._native_ctrl_port} failed: {e}',
                  flush=True)
            return False
        finally:
            if hub is not None:
                try:
                    hub.close()
                except Exception:
                    pass

    def reset_instance(self, inst_id):
        """Stop/start scenario for instance. Returns True on success."""
        if self._native_ctrl_port is not None:
            return self._native_reset_instance()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self._timeout)
        try:
            s.connect((self._host, self._port))
            msg = json.dumps({'cmd': 'reset_instance', 'id': inst_id})
            s.sendall(msg.encode() + b'\n')
            buf = b''
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    return False
                buf += chunk
                if b'\n' in buf:
                    data = json.loads(buf.split(b'\n')[0].decode())
                    return data.get('status') == 'ok'
        except Exception:
            return False
        finally:
            s.close()


class MoraiRacingNumeric(gym.Env):
    """Single MORAI racing environment with fstep synchronous control.

    Communicates via:
    - TCP fstep: Step + SaveData for deterministic frame advance
    - UDP ManualControl: throttle/brake/steering
    - UDP VehicleInfo: vehicle state reception

    Returns 379-dim feature vector observations.
    """

    metadata = {'render_modes': []}

    # Termination thresholds (paper: only time limit + lap completion)
    # No early termination for off-track, wall contact, or stall.
    # Continuous penalties (R_soc, R_w, R_ts) teach avoidance.
    NO_PROGRESS_STEPS = 200     # 20s at 10Hz - safety net only
    NO_PROGRESS_THRESHOLD_M = 2.0  # must travel 2m in NO_PROGRESS_STEPS
    MAX_DELTA_STEER = 0.028
    IDLE_THROTTLE = 0.15        # GT Sophy idle torque

    def __init__(
        self,
        sim_host='127.0.0.1',
        fstep_port=9093,
        vinfo_port=9092,
        manual_port=9095,
        cmd_port=7200,
        max_steps=6000,
        spawn_idx=-1,
        initial_speed_kmh=0,
        sim_fps=10,
        index=0,
        obs_dim=563,
        track_data_path=None,
        pitin_track_data_path=None,
        pitout_track_data_path=None,
        harness_host=None,
        instance_id=0,
        native_ctrl_port=None,
        native_suite_path=None,
    ):
        """
        Args:
            sim_host: simulator server IP
            fstep_port: TCP fstep port (9093 + instance*100)
            vinfo_port: UDP VehicleInfo port (veh_info_base + instance*100)
            manual_port: UDP ManualControl port (fstep+2 for first car)
            cmd_port: TCP cmd port (unused remotely, kept for compat)
            max_steps: max steps per episode
            spawn_idx: -1 for random, >=0 for fixed
            initial_speed_kmh: initial speed (unused, for compat)
            sim_fps: effective control rate (fstep Hz)
            index: environment index (for logging)
            obs_dim: observation dimension
            track_data_path: track data JSON path
            pitin_track_data_path: optional pit-in track data JSON path
            pitout_track_data_path: optional pit-out track data JSON path
            harness_host: harness_server IP (defaults to sim_host)
            instance_id: harness instance ID for reset
        """
        super().__init__()

        self._sim_host = sim_host
        self._fstep_port = fstep_port
        self._vinfo_port = vinfo_port
        self._manual_port = manual_port
        self._max_steps = max_steps
        self._spawn_idx = spawn_idx
        self._sim_fps = sim_fps
        self._index = index
        self._obs_dim = obs_dim
        self._use_lookahead5_obs = int(obs_dim) in (
            OBS_DIM_LOOKAHEAD5,
            MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
            SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
        )
        self._instance_id = instance_id
        self._native_ctrl_port = (
            int(native_ctrl_port) if native_ctrl_port is not None else None)
        self._native_suite_path = (
            str(native_suite_path).strip() if native_suite_path else '')
        self._native_hub = None
        self._harness = HarnessResetClient(
            harness_host or sim_host,
            native_ctrl_port=self._native_ctrl_port,
            suite_path=self._native_suite_path,
            sim_fps=sim_fps,
        )
        self._lap_limit = 0.0

        # Observation & action spaces (z-score normalized, wider bounds)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Transport
        if self._native_ctrl_port is not None:
            self._native_hub = NativeControlHub(
                host=sim_host, port=self._native_ctrl_port, timeout=10)
            self._fstep = NativeFstepClient(
                host=sim_host,
                port=self._native_ctrl_port,
                hub=self._native_hub,
            )
        else:
            self._fstep = FstepClient(host=sim_host, port=fstep_port)
        self._vinfo = VehicleInfoReceiver(port=vinfo_port)
        if self._native_ctrl_port is not None:
            self._manual = NativeManualControlSender(
                host=sim_host,
                port=self._native_ctrl_port,
                entity_id='Car_1',
                hub=self._native_hub,
            )
        else:
            self._manual = ManualControlSender(port=manual_port, host=sim_host)

        # Geometry & features
        self._geo = TrackGeometry(
            track_data_path,
            pitin_track_data_path=pitin_track_data_path,
            pitout_track_data_path=pitout_track_data_path)
        self._features = FeatureBuilder(self._geo)
        self._reward = RewardComputer(self._geo)

        # Episode state
        self._step_count = 0
        self._last_vinfo = None
        self._prev_steer = 0.0
        self._consecutive_errors = 0
        self._dead = False
        self._prev_accel = 0.0
        self._actual_steer = 0.0
        self._no_progress_count = 0
        self._last_total_progress_m = 0.0
        self._last_progress = 0.0
        self._last_cl_idx = 0
        self._spawn_progress = 0.0
        self._episode_count = 0
        self._episode_reward = 0.0
        self._episode_length = 0
        self._last_info = {}
        self._connected = False


    def _connect(self):
        """Connect TCP fstep and open UDP sockets."""
        if self._connected:
            return
        self._vinfo.open()
        self._fstep.connect()  # raises OSError on failure
        self._connected = True

    def _brake_to_stop(self, max_frames=300):
        """Apply full brake until car stops (fallback reset)."""
        for _ in range(max_frames):
            self._manual.send(throttle=0.0, brake=1.0, steering=0.0)
            try:
                self._fstep.step_and_save(1)
            except (ConnectionError, OSError):
                break
            time.sleep(0.01)
            vinfo = self._vinfo.recv_single(timeout=0.2)
            if vinfo:
                speed = math.sqrt(vinfo['vx']**2 + vinfo['vy']**2 +
                                  vinfo['vz']**2)
                if speed < 0.3:
                    break

    def _get_vinfo_via_fstep(self):
        """Do fstep cycles to get fresh VehicleInfo.

        Multiple attempts: step ??wait ??receive. The first step after
        connect may not produce VehicleInfo (simulator warmup).
        """
        if not self._connected:
            return None
        for attempt in range(5):
            self._manual.send(throttle=0.0, brake=1.0, steering=0.0)
            try:
                self._fstep.step_and_save(1)
            except (ConnectionError, OSError, AttributeError):
                return None
            # TCP fstep is synchronous; no UDP-arrival sleep needed.
            vinfo = self._vinfo.recv_single(timeout=1.0)
            if vinfo:
                return vinfo
            self._vinfo.drain()
        return None

    def _harness_reset(self):
        """Full harness reset: stop/start scenario ??fresh fstep. Returns vinfo or None."""
        if self._connected:
            self._fstep.close()
            self._connected = False
        harness_ok = self._harness.reset_instance(self._instance_id)
        if harness_ok:
            time.sleep(0.5)
        if self._native_ctrl_port is not None:
            self._fstep = NativeFstepClient(
                host=self._sim_host,
                port=self._native_ctrl_port,
                hub=self._native_hub,
            )
        else:
            self._fstep = FstepClient(
                host=self._sim_host, port=self._fstep_port)
        try:
            self._connect()
        except OSError:
            pass
        self._vinfo.drain()
        return self._get_vinfo_via_fstep()

    def reset(self, seed=None, options=None):
        """Reset environment. Returns (obs, info).

        Two-tier reset:
        1. Fast path: brake to stop at current position (no harness TCP).
           If car is off-track after braking, fall through to slow path.
        2. Slow path: harness stop/start to restart scenario (back to spawn).
           Used when fstep is broken or car is off-track.
        """
        vinfo = None

        if self._episode_count > 0:
            # Brake to stop at current position (no harness reset)
            if self._connected:
                self._vinfo.drain()
                self._brake_to_stop()
                self._vinfo.drain()
                vinfo = self._get_vinfo_via_fstep()

            # Fallback: fstep broken - harness reset
            if vinfo is None:
                vinfo = self._harness_reset()

        # First episode (initial connect)
        if vinfo is None:
            try:
                self._connect()
            except OSError:
                pass
            self._vinfo.drain()
            vinfo = self._get_vinfo_via_fstep()

        if not vinfo:
            print(f'[Env{self._index}] No VehicleInfo after reset attempt')
            return self._default_obs(), self._default_info()

        # Reset episode state
        self._step_count = 0
        self._last_vinfo = vinfo
        self._prev_steer = 0.0
        self._prev_accel = 0.0
        self._actual_steer = 0.0
        self._no_progress_count = 0
        self._last_total_progress_m = 0.0
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_count += 1

        # Initialize progress tracking
        progress, idx = self._geo.get_track_progress_sequential(
            vinfo['x'], vinfo['y'], 0, window=len(self._geo._centerline)
        )
        n = self._geo.num_centerline_points
        if idx >= n - 3:
            d0 = np.sqrt(np.sum(
                (self._geo._centerline[0] - [vinfo['x'], vinfo['y']])**2))
            di = np.sqrt(np.sum(
                (self._geo._centerline[idx] - [vinfo['x'], vinfo['y']])**2))
            if abs(d0 - di) < 5.0:
                idx = 0
                progress = 0.0

        self._last_progress = progress
        self._last_cl_idx = idx
        self._spawn_progress = progress

        # Log spawn info (first 3 episodes only)
        if self._episode_count <= 3:
            print(f'[Env{self._index}] SPAWN prog={progress:.3f} '
                  f'yaw={vinfo["rot_z"]:.1f}째 '
                  f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                  f'vx={vinfo["vx"]:.1f} vy={vinfo["vy"]:.1f}',
                  flush=True)

        # Reset feature builder and reward computer
        self._features.reset(dt=1.0 / self._sim_fps)
        self._reward.reset(spawn_progress=progress, dt=1.0 / self._sim_fps)

        build_obs = (
            self._features.build_lookahead5
            if self._use_lookahead5_obs else self._features.build
        )
        obs = build_obs(
            vinfo, progress, 0, self._max_steps,
            self._prev_steer, self._prev_accel,
            is_off_course=False, is_wall_contact=False,
        )

        info = self._make_info(vinfo, progress)
        self._last_info = info

        return obs, info

    def step(self, action):
        """Execute one step via fstep protocol.

        Pipeline: ManualControl UDP ??fstep Step ??fstep SaveData ??VehicleInfo UDP

        Args:
            action: np.ndarray (2,) = [steer, accel] in [-1, 1]

        Returns:
            obs, reward, terminated, truncated, info
        """
        if self._dead:
            time.sleep(0.5)  # don't busy-loop
            return self._default_obs(), 0.0, False, False, self._default_info()

        self._connect()

        # Action mapping: absolute steering (GT Sophy paper)
        self._actual_steer = np.clip(float(action[0]), -1.0, 1.0)
        accel_raw = float(action[1])

        # Map accel to throttle/brake (idle torque: car always creeps forward)
        if accel_raw >= 0:
            throttle = max(self.IDLE_THROTTLE, float(accel_raw))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(-accel_raw)

        # 1. Send ManualControl UDP
        self._manual.send(throttle=throttle, brake=brake,
                          steering=self._actual_steer)

        # 2. fstep Step + SaveData (synchronous frame advance)
        try:
            self._fstep.step_and_save(1)
            self._consecutive_errors = 0
        except (ConnectionError, OSError) as e:
            self._consecutive_errors += 1
            if self._consecutive_errors <= 3 or self._consecutive_errors % 200 == 0:
                print(f'[Env{self._index}] fstep error '
                      f'({self._consecutive_errors}x): {e}', flush=True)
            self._fstep.close()
            self._connected = False
            if self._consecutive_errors >= 10:
                print(f'[Env{self._index}] DEAD after {self._consecutive_errors} '
                      f'consecutive errors, disabling', flush=True)
                self._dead = True
            elif self._consecutive_errors > 5:
                time.sleep(1.0)  # backoff for dying instances
            return self._default_obs(), 0.0, True, False, {
                **self._default_info(), 'terminal_reason': 'no_data'
            }

        # 3. Read VehicleInfo UDP (triggered by SaveData; TCP fstep already
        # waited for sim broadcast, so no UDP-arrival sleep needed).
        vinfo = self._vinfo.recv_single(timeout=2.0)

        if not vinfo:
            return self._default_obs(), 0.0, True, False, {
                **self._default_info(), 'terminal_reason': 'no_data'
            }

        self._step_count += 1
        self._last_vinfo = vinfo

        # Compute progress
        progress, self._last_cl_idx = self._geo.get_track_progress_sequential(
            vinfo['x'], vinfo['y'], self._last_cl_idx
        )

        # Compute speed
        speed_ms = math.sqrt(vinfo['vx']**2 + vinfo['vy']**2 + vinfo['vz']**2)
        speed_kmh = speed_ms * 3.6

        # Off-course detection (GT Sophy: drivable area polygon)
        off_course = self._geo.is_off_course(vinfo['x'], vinfo['y'])

        # Vehicle body slip angle for R_ts
        # VehicleInfo vx/vy are already local frame
        fwd_speed = vinfo['vx']
        slip_angle = vinfo.get('slip_angle', 0.0)
        if slip_angle == 0.0 and abs(fwd_speed) > 1.0:
            slip_angle = math.atan2(vinfo['vy'], abs(fwd_speed))

        # Per-tyre slip (from wheel template, fallback to body slip)
        tyre_sa = None
        tyre_sr = None
        if all(k in vinfo for k in ('slip_angle_fl', 'slip_angle_fr', 'slip_angle_rl', 'slip_angle_rr')):
            tyre_sa = [vinfo['slip_angle_fl'], vinfo['slip_angle_fr'],
                       vinfo['slip_angle_rl'], vinfo['slip_angle_rr']]
            tyre_sr = [vinfo.get('slip_ratio_fl', 0), vinfo.get('slip_ratio_fr', 0),
                       vinfo.get('slip_ratio_rl', 0), vinfo.get('slip_ratio_rr', 0)]

        # Compute reward
        reward, reward_info = self._reward.compute(
            vinfo['x'], vinfo['y'], speed_kmh, progress,
            is_off_course=off_course,
            slip_angle=slip_angle,
            steer=self._actual_steer,
            yaw_deg=vinfo.get('rot_z', 0.0),
            tyre_slip_angles=tyre_sa,
            tyre_slip_ratios=tyre_sr,
        )

        # Paper-faithful: no early termination for off-track/wall/stall
        # Only penalty via reward (R_soc, R_w already in reward.compute)
        terminated = False
        terminal_reason = ''

        # Wall distance via SDF (8-point vehicle bounding box)
        min_wall = self._geo.get_wall_sdf(
            vinfo['x'], vinfo['y'], vinfo.get('rot_z', 0.0))

        # No progress safety net (cumulative meters - no wrap issues)
        current_m = self._reward.total_progress_m
        distance_since_check = current_m - self._last_total_progress_m
        if distance_since_check >= self.NO_PROGRESS_THRESHOLD_M:
            self._no_progress_count = 0
            self._last_total_progress_m = current_m
        else:
            self._no_progress_count += 1
            if self._no_progress_count > self.NO_PROGRESS_STEPS:
                terminated = True
                terminal_reason = 'stall'

        # Max steps (truncation)
        truncated = False
        lap_limit_active = (
            self._lap_limit > 0.0 and
            (self._lap_limit_car_idx < 0 or 0 == self._lap_limit_car_idx)
        )
        if lap_limit_active and self._reward.total_progress >= self._lap_limit:
            truncated = True
            if not terminated:
                if abs(self._lap_limit - round(self._lap_limit)) < 1e-6:
                    terminal_reason = f'lap_limit_{int(round(self._lap_limit))}'
                else:
                    terminal_reason = 'lap_limit'
        if not truncated and self._max_steps > 0 and self._step_count >= self._max_steps:
            truncated = True
            if not terminated:
                terminal_reason = 'max_steps'

        # Build observation
        wall_contact = min_wall < self._reward.WALL_CONTACT_DIST
        build_obs = (
            self._features.build_lookahead5
            if self._use_lookahead5_obs else self._features.build
        )
        obs = build_obs(
            vinfo, progress, self._step_count, self._max_steps,
            self._prev_steer, self._prev_accel,
            is_off_course=off_course, is_wall_contact=wall_contact,
        )

        # Update state
        self._prev_steer = self._actual_steer
        self._prev_accel = accel_raw
        self._last_progress = progress
        self._episode_reward += reward
        self._episode_length += 1

        # Build info
        info = self._make_info(vinfo, progress)
        info['reward_info'] = reward_info

        if terminated or truncated:
            info['episode'] = {
                'r': self._episode_reward,
                'l': self._episode_length,
            }
            info['terminal_reason'] = terminal_reason

        self._last_info = info

        return obs, float(reward), terminated, truncated, info

    def _make_info(self, vinfo, progress):
        speed_ms = math.sqrt(vinfo['vx']**2 + vinfo['vy']**2 + vinfo['vz']**2)
        return {
            'speed_kmh': speed_ms * 3.6,
            'progress': progress,
            'total_progress': self._reward.total_progress,
            'spawn_progress': self._spawn_progress,
            'ego_x': vinfo['x'],
            'ego_y': vinfo['y'],
            'yaw_deg': vinfo.get('rot_z', 0.0),
            'lap_count': self._reward.lap_count,
            'collision': False,
            'off_track': False,
            'terminal_reason': '',
        }

    def _default_obs(self):
        return np.zeros(self._obs_dim, dtype=np.float32)

    def _default_info(self):
        return {'speed_kmh': 0.0, 'progress': 0.0, 'terminal_reason': 'error'}

    def close(self):
        """Cleanup transport."""
        try:
            self._fstep.close()
        except Exception:
            pass
        try:
            self._vinfo.close()
        except Exception:
            pass
        try:
            self._manual.close()
        except Exception:
            pass


class MoraiMultiCarInstance:
    """Manages one MORAI instance with N cars sharing one fstep.

    One fstep Step call advances all N cars simultaneously.
    VehicleInfo packet contains all N cars' data (108B 횞 N).
    Each car has its own ManualControl UDP port.

    Port layout for instance with fstep_port P:
      fstep TCP: P
      VehicleInfo UDP: vinfo_port (single recv for all cars)
      ManualControl UDP: P+2 (Car_1), P+3 (Car_2), ..., P+1+N (Car_N)
    """

    NO_PROGRESS_STEPS = 200     # 20s at 10Hz - paper-faithful safety net
    NO_PROGRESS_THRESHOLD_M = 2.0  # must travel 2m in NO_PROGRESS_STEPS
    STUCK_SPEED_KMH = 10.0      # speed threshold for stuck detection
    STUCK_STEPS = 3              # 0.3s at 10Hz
    POS_STUCK_DIST = 2.0        # meters - backup for stuck_speed
    POS_STUCK_STEPS = 10         # 1s at 10Hz
    RESPAWN_YAW_TOL_DEG = 35.0  # teleport reset must roughly align to track heading
    IDLE_THROTTLE = 0.15        # GT Sophy idle torque - car always creeps forward
    MAX_SPEED_KMH = 999.0      # disabled - let RL learn speed control
    STEER_SCALE = 0.4          # absolute mode: [-1,1] ??[-0.4,0.4]
    MAX_DELTA_STEER = 0.028    # absolute mode: steering rate limit per step
    DELTA_STEER_SCALE = 0.12   # delta mode: 짹3째/step (paper faithful)
    DELTA_ACCEL_SCALE = 0.15   # (unused - accel is absolute)
    # Parking lot for dead cars (inside track loop, far from racing line)
    PARKING_BASE_X = 800.0
    PARKING_BASE_Y = -900.0
    PARKING_Z = 5.0
    PARKING_SPACING = 4.0
    PARKING_COLS = 4
    HARD_OUT_OF_BOUNDS_SDF = -3.0

    # Straight sections with 100m safety margin before corners
    SPAWN_RANGES = [
        (0.014, 0.093), (0.132, 0.276), (0.314, 0.381), (0.417, 0.431),
        (0.541, 0.578), (0.617, 0.693), (0.842, 0.867), (0.906, 0.973),
    ]
    PHASE1_INITIAL_BASE_RANGES = [
        # Keep the whole 4-car phase1 cluster on the long straight instead of
        # letting trailing cars spill into the excluded corner zones.
        (0.136, 0.152),
    ]
    MC7_PHASE1_ANCHOR_RANGES = [
        # Favor long, safe straights and avoid the start/finish wrap zone.
        (0.132, 0.276),
        (0.314, 0.381),
        (0.541, 0.578),
        (0.617, 0.693),
        (0.906, 0.973),
    ]
    PHASE1_INITIAL_GAP = 0.04
    def __init__(self, instance_id, sim_host, fstep_port, vinfo_port,
                 n_cars, config, env_start_idx, spawn_idx=-1, harness_host=None,
                 camera_port=None,
                 terminate_on_collision=True, terminate_on_off_track=True,
                 terminate_on_wall_contact=True, terminate_on_impact=True,
                 terminate_on_hard_out_of_bounds=False,
                 off_track_jam_steps=0,
                 wall_contact_jam_steps=0,
                 scenario_reset_on_any_done=False,
                 teleport_reset_on_done=False,
                 native_ctrl_port=None,
                 native_suite_path=None,
                 instance_slot=None):
        self.instance_id = instance_id
        self.n_cars = n_cars
        self._sim_host = sim_host
        self._fstep_port = fstep_port
        self._obs_dim = config.obs_dim
        self._max_steps = config.max_steps
        timing_mode = str(getattr(config, 'timing_mode', 'fixed_hold') or 'fixed_hold').lower()
        if timing_mode == 'fractional_sensor_policy':
            self._sim_fps = float(getattr(config, 'sim_tick_hz', 0.0) or config.sim_fps)
        else:
            self._sim_fps = float(config.sim_fps)
        self._timing_mode = timing_mode
        self._track_data_path = (
            str(getattr(config, 'track_data_path', '') or '').strip() or None)
        self._pitin_track_data_path = (
            str(getattr(config, 'pitin_track_data_path', '') or '').strip() or None)
        self._pitout_track_data_path = (
            str(getattr(config, 'pitout_track_data_path', '') or '').strip() or None)
        self._native_ctrl_port = (
            int(native_ctrl_port) if native_ctrl_port is not None else None)
        self._native_suite_path = (
            str(native_suite_path).strip() if native_suite_path else '')
        self._native_hub = None
        # camera_port: single int or list of ints (one per car)
        if camera_port is None:
            self._camera_ports = []
        elif isinstance(camera_port, (list, tuple)):
            self._camera_ports = [int(p) for p in camera_port]
        else:
            self._camera_ports = [int(camera_port)]
        self._steer_only = getattr(config, 'steer_only', False)
        self._delta_steer_scale = float(
            getattr(config, 'delta_steer_scale', self.DELTA_STEER_SCALE))
        self._spawn_idx = spawn_idx
        self._instance_slot = int(instance_slot) if instance_slot is not None else int(instance_id)
        self._terminate_on_collision = terminate_on_collision
        self._terminate_on_off_track = terminate_on_off_track
        self._terminate_on_wall_contact = terminate_on_wall_contact
        self._terminate_on_impact = terminate_on_impact
        self._terminate_on_hard_out_of_bounds = terminate_on_hard_out_of_bounds
        self._off_track_jam_steps = int(off_track_jam_steps)
        self._wall_contact_jam_steps = int(wall_contact_jam_steps)
        self._scenario_reset_on_any_done = bool(scenario_reset_on_any_done)
        self._teleport_reset_on_done = bool(teleport_reset_on_done)
        self._teleport_reset_all_on_learner_done = bool(
            getattr(config, 'teleport_reset_all_on_learner_done', False))
        self._freeze_opponents_on_done = False  # permanently disabled
        self._cluster_spawn_fn = None
        self._hard_out_of_bounds_sdf = float(
            getattr(config, 'hard_out_of_bounds_sdf', self.HARD_OUT_OF_BOUNDS_SDF))
        self._hard_out_of_bounds_source = str(
            getattr(config, 'hard_out_of_bounds_source', 'road_area') or 'road_area'
        ).strip().lower()
        if self._hard_out_of_bounds_source not in ('road_area', 'total_area'):
            self._hard_out_of_bounds_source = 'road_area'
        self._reward_road_exit_step_penalty = float(
            getattr(config, 'reward_road_exit_step_penalty', 0.0) or 0.0)
        self._reward_recovery_success_bonus = 0.0
        self._recovery_success_wheels_out_threshold = 0
        self._reward_recovery_sdf_weight = float(
            getattr(config, 'reward_recovery_sdf_weight', 0.0) or 0.0)
        self._reward_recovery_sdf_delta_cap = float(
            getattr(config, 'reward_recovery_sdf_delta_cap', 1.0) or 1.0)
        self._reward_road_wall_margin_weight = float(
            getattr(config, 'reward_road_wall_margin_weight', 0.0) or 0.0)
        self._road_wall_margin_m = float(
            getattr(config, 'road_wall_margin_m', 1.0) or 1.0)
        self._reward_road_wall_margin_cap = float(
            getattr(config, 'reward_road_wall_margin_cap', 0.15) or 0.15)
        self._reward_total_exit_step_penalty = float(
            getattr(config, 'reward_total_exit_step_penalty', 0.0) or 0.0)
        self._reward_total_exit_speed_weight = float(
            getattr(config, 'reward_total_exit_speed_weight', 0.0) or 0.0)
        self._reward_total_exit_depth_weight = float(
            getattr(config, 'reward_total_exit_depth_weight', 0.0) or 0.0)
        self._stuck_speed_kmh = float(
            getattr(config, 'stuck_speed_kmh', self.STUCK_SPEED_KMH))
        self._stuck_steps = int(
            getattr(config, 'stuck_steps', self.STUCK_STEPS))
        self._pos_stuck_dist = float(
            getattr(config, 'pos_stuck_dist', self.POS_STUCK_DIST))
        self._pos_stuck_steps = int(
            getattr(config, 'pos_stuck_steps', self.POS_STUCK_STEPS))
        self._respawn_yaw_tolerance_deg = float(
            getattr(config, 'respawn_yaw_tolerance_deg', self.RESPAWN_YAW_TOL_DEG))
        self._no_progress_steps = int(
            getattr(config, 'no_progress_steps', self.NO_PROGRESS_STEPS))
        self._no_progress_threshold_m = float(
            getattr(config, 'no_progress_threshold_m', self.NO_PROGRESS_THRESHOLD_M))
        self._scenario_reset_alive_threshold = int(
            getattr(config, 'scenario_reset_alive_threshold', 0) or 0)

        # Shared transport (one per instance)
        if self._native_ctrl_port is not None:
            self._native_hub = NativeControlHub(
                host=sim_host, port=self._native_ctrl_port, timeout=10)
            self._fstep = NativeFstepClient(
                host=sim_host,
                port=self._native_ctrl_port,
                hub=self._native_hub,
            )
        else:
            self._fstep = FstepClient(host=sim_host, port=fstep_port)
        # VehicleInfo: one receiver per car (per-car VI ports)
        if isinstance(vinfo_port, (list, tuple)):
            self._vinfo_ports = [int(p) for p in vinfo_port]
        else:
            self._vinfo_ports = [int(vinfo_port)]
        self._vinfos_list = [VehicleInfoReceiver(port=p) for p in self._vinfo_ports]
        self._vinfo = self._vinfos_list[0]  # backward compat for single-car code
        self._collisions = CollisionEventReceiver(port=fstep_port + 1)
        self._camera_receiver = None
        if self._camera_ports:
            self._camera_receiver = MultiCameraUdpReceiver(
                bind_ip='0.0.0.0',
                ports=self._camera_ports,
            )
            self._camera_receiver.start()
        self._harness = HarnessResetClient(
            harness_host or sim_host,
            native_ctrl_port=self._native_ctrl_port,
            suite_path=self._native_suite_path,
            sim_fps=self._sim_fps,
        )
        self._connected = False
        self._consecutive_errors = 0

        # Async reset state
        self._resetting = False
        self._reset_ready = False  # set by bg thread, consumed by step()
        self._reset_thread = None

        # Shared geometry
        self._geo = TrackGeometry(
            self._track_data_path,
            pitin_track_data_path=self._pitin_track_data_path,
            pitout_track_data_path=self._pitout_track_data_path)

        # Per-car state
        self.env_start_idx = env_start_idx
        self._entity_ids = [f'Car_{c + 1}' for c in range(n_cars)]
        self._entity_id_to_idx = {
            entity_id: idx for idx, entity_id in enumerate(self._entity_ids)
        }
        if self._native_ctrl_port is not None:
            self._manuals = [
                NativeManualControlSender(
                    host=sim_host,
                    port=self._native_ctrl_port,
                    entity_id=f'Car_{c + 1}',
                    hub=self._native_hub,
                )
                for c in range(n_cars)
            ]
            self._transforms = [
                NativeTransformControlSender(
                    host=sim_host,
                    port=self._native_ctrl_port,
                    entity_id=f'Car_{c + 1}',
                    hub=self._native_hub,
                )
                for c in range(n_cars)
            ]
        else:
            self._manuals = [
                ManualControlSender(port=fstep_port + 2 + c, host=sim_host)
                for c in range(n_cars)
            ]
            self._transforms = [
                TransformControlSender(port=fstep_port + 2 + n_cars + c, host=sim_host)
                for c in range(n_cars)
            ]
        self._features = [FeatureBuilder(self._geo) for _ in range(n_cars)]
        self._rewards = [RewardComputer(self._geo) for _ in range(n_cars)]
        for reward in self._rewards:
            reward.W_C = float(getattr(config, 'reward_collision_weight', reward.W_C))
            reward.W_PS = float(getattr(config, 'reward_passing_weight', reward.W_PS))
            reward.PS_WINDOW_REAR_M = float(
                getattr(config, 'reward_passing_window_rear_m', reward.PS_WINDOW_REAR_M)
            )
            reward.PS_WINDOW_FRONT_M = float(
                getattr(config, 'reward_passing_window_front_m', reward.PS_WINDOW_FRONT_M)
            )
            reward.W_V = float(
                getattr(config, 'reward_collision_velocity_weight', reward.W_V)
            )
            reward.OFFTRACK_MODE = str(
                getattr(config, 'reward_offtrack_mode', reward.OFFTRACK_MODE)
            )
            reward.WALL_MODE = str(
                getattr(config, 'reward_wall_mode', reward.WALL_MODE)
            )
            reward.W_SOC_LINEAR = float(
                getattr(config, 'reward_offtrack_linear_weight', reward.W_SOC_LINEAR)
            )
            reward.W_W_LINEAR = float(
                getattr(config, 'reward_wall_linear_weight', reward.W_W_LINEAR)
            )
            reward.LAP_COMPLETE_BONUS = float(
                getattr(config, 'reward_lap_complete_bonus', reward.LAP_COMPLETE_BONUS)
            )
            reward.FINISH_BONUS = float(
                getattr(config, 'reward_finish_bonus', reward.FINISH_BONUS)
            )
            reward.W_SC = float(
                getattr(config, 'reward_steer_change_weight', reward.W_SC))
            reward.W_SH = float(
                getattr(config, 'reward_steer_history_weight', reward.W_SH))
            reward.STEER_HISTORY_SHARPNESS = float(
                getattr(config, 'reward_steer_history_sharpness',
                        reward.STEER_HISTORY_SHARPNESS))
            reward.STEER_HISTORY_OFFSET = float(
                getattr(config, 'reward_steer_history_offset',
                        reward.STEER_HISTORY_OFFSET))
            reward.STEER_HISTORY_DEADZONE = float(
                getattr(config, 'reward_steer_history_deadzone',
                        reward.STEER_HISTORY_DEADZONE))
            reward.RESET_PENALTY = float(
                getattr(config, 'reward_reset_penalty', reward.RESET_PENALTY))
        self._enable_overtake_logging = bool(
            getattr(config, 'multicar_overtake_logging', True))
        self._reset_penalty_on_stuck = bool(
            getattr(config, 'reset_penalty_on_stuck', True))
        self._interaction_engage_min_gap_m = float(
            getattr(config, 'interaction_engage_min_gap_m', 5.0) or 5.0)
        self._interaction_engage_max_gap_m = float(
            getattr(config, 'interaction_engage_max_gap_m', 40.0) or 40.0)
        self._interaction_lateral_window_m = float(
            getattr(config, 'interaction_lateral_window_m', 3.5) or 3.5)
        self._interaction_cross_deadband_m = float(
            getattr(config, 'interaction_cross_deadband_m', 5.0) or 5.0)
        self._interaction_confirm_gap_m = float(
            getattr(config, 'interaction_confirm_gap_m', 8.0) or 8.0)
        self._interaction_confirm_steps = int(
            getattr(config, 'interaction_confirm_steps', 20) or 20)
        self._reward_dynamic_pass_bonus = float(
            getattr(config, 'reward_dynamic_pass_bonus', 0.0) or 0.0)
        self._reward_frozen_bypass_bonus = float(
            getattr(config, 'reward_frozen_bypass_bonus', 0.0) or 0.0)
        self._dirty_pass_window_steps = int(
            getattr(config, 'reward_dirty_pass_window_steps', 20) or 0)
        self._dirty_pass_min_rel_speed_kmh = float(
            getattr(config, 'reward_dirty_pass_min_rel_speed_kmh', 20.0) or 0.0)
        self._dirty_pass_penalty = float(
            getattr(config, 'reward_dirty_pass_penalty', 0.0) or 0.0)
        self._slip_estimator_enabled = bool(
            getattr(config, 'slip_estimator_enabled', False))
        self._slip_dataset_collect = bool(
            getattr(config, 'slip_dataset_collect', False))
        self._learner_speed_cap_kmh = float(
            getattr(config, 'learner_speed_cap_kmh', 0.0) or 0.0)
        self._learner_speed_cap_coast_band_kmh = float(
            getattr(config, 'learner_speed_cap_coast_band_kmh', 3.0) or 0.0)
        self._learner_speed_cap_brake_band_kmh = float(
            getattr(config, 'learner_speed_cap_brake_band_kmh', 8.0) or 0.0)
        # NPC random speed cap - sampled per-respawn for realcar mode opponents
        # so the frozen 32M actor can't run at full pace and the ego has a
        # chance to overtake. Defaults match the user's 100~150 km/h spec.
        self._npc_speed_cap_min_kmh = float(
            getattr(config, 'npc_speed_cap_min_kmh', 100.0) or 0.0)
        self._npc_speed_cap_max_kmh = float(
            getattr(config, 'npc_speed_cap_max_kmh', 150.0) or 0.0)
        self._npc_speed_caps = [0.0] * n_cars
        # NPC distance-based respawn: when ego pulls more than a fixed distance
        # ahead of an NPC, teleport the trailing NPC back into ego's lookahead.
        # The trigger is intentionally speed-independent; spawn distance still
        # uses the multi_ghost-style lookahead radius below.
        self._npc_teleport_behind_m = float(
            getattr(config, 'npc_teleport_behind_m', 100.0))
        self._npc_teleport_min_factor = float(
            getattr(config, 'npc_teleport_min_factor', 0.5))
        self._npc_teleport_max_factor = float(
            getattr(config, 'npc_teleport_max_factor', 1.0))
        self._npc_teleport_cooldown_steps = int(
            getattr(config, 'npc_teleport_cooldown_steps', 10))
        self._npc_teleport_cooldowns = [0] * n_cars
        self._npc_initial_ahead_min_m = float(
            getattr(config, 'npc_initial_ahead_min_m', 40.0))
        self._npc_initial_ahead_max_m = float(
            getattr(config, 'npc_initial_ahead_max_m', 120.0))
        if self._npc_initial_ahead_max_m < self._npc_initial_ahead_min_m:
            self._npc_initial_ahead_max_m = self._npc_initial_ahead_min_m

        # Per-car episode state
        self._step_counts = [0] * n_cars
        self._last_vinfos = [None] * n_cars
        self._prev_steers = [0.0] * n_cars
        self._prev_accels = [0.0] * n_cars
        self._actual_steers = [0.0] * n_cars
        self._actual_accels = [0.5] * n_cars
        self._policy_hold_steps = max(
            1, int(getattr(config, 'policy_hold_steps', 1) or 1))
        self._sim_tick_hz = max(float(self._sim_fps), 1.0)
        self._sensor_hz = float(getattr(config, 'sensor_hz', 0.0) or 0.0)
        self._policy_hz = float(getattr(config, 'policy_hz', 0.0) or 0.0)
        if self._timing_mode == 'fractional_sensor_policy':
            if self._policy_hz <= 0.0:
                self._policy_hz = self._sensor_hz
            if self._sensor_hz <= 0.0:
                self._sensor_hz = self._policy_hz
            if self._policy_hz <= 0.0:
                raise ValueError(
                    'fractional_sensor_policy requires policy_hz or sensor_hz')
        else:
            self._policy_hz = self._sim_tick_hz / float(self._policy_hold_steps)
            self._sensor_hz = self._policy_hz
        self._fractional_policy_step_idx = 0
        self._fixed_step_steer_interp = str(
            getattr(config, 'fixed_step_steer_interp', 'hold') or 'hold'
        ).lower()
        if self._fixed_step_steer_interp not in ('hold', 'linear'):
            self._fixed_step_steer_interp = 'hold'
        self._raw_action_delay_prob = float(
            getattr(config, 'raw_action_delay_prob', 0.0) or 0.0)
        self._raw_action_delay_min_ticks = max(
            0, int(getattr(config, 'raw_action_delay_min_ticks', 0) or 0))
        self._raw_action_delay_max_ticks = max(
            0, int(getattr(config, 'raw_action_delay_max_ticks', 0) or 0))
        if self._raw_action_delay_max_ticks < self._raw_action_delay_min_ticks:
            self._raw_action_delay_max_ticks = self._raw_action_delay_min_ticks
        self._raw_action_delay_mode = str(
            getattr(config, 'raw_action_delay_mode', 'late_apply') or 'late_apply'
        ).lower()
        if self._raw_action_delay_mode not in (
                'late_apply', 'skip_on_delay', 'latest_ready'):
            self._raw_action_delay_mode = 'late_apply'
        self._raw_action_delay_enabled = (
            self._raw_action_delay_prob > 0.0
            and self._raw_action_delay_max_ticks > 0
        )
        self._policy_action_delay_prob = float(
            getattr(config, 'policy_action_delay_prob', 0.0) or 0.0)
        self._policy_action_delay_mode = str(
            getattr(config, 'policy_action_delay_mode', 'latest_ready')
            or 'latest_ready'
        ).lower()
        if self._policy_action_delay_mode not in ('latest_ready', 'late_apply'):
            self._policy_action_delay_mode = 'latest_ready'
        self._policy_action_delay_min_steps = max(
            0, int(getattr(config, 'policy_action_delay_min_steps', 0) or 0))
        self._policy_action_delay_max_steps = max(
            0, int(getattr(config, 'policy_action_delay_max_steps', 0) or 0))
        if (self._policy_action_delay_max_steps
                < self._policy_action_delay_min_steps):
            self._policy_action_delay_max_steps = self._policy_action_delay_min_steps
        self._policy_action_delay_tail_prob = float(
            getattr(config, 'policy_action_delay_tail_prob', 0.0) or 0.0)
        self._policy_action_delay_tail_min_steps = max(
            0, int(getattr(config, 'policy_action_delay_tail_min_steps', 0) or 0))
        self._policy_action_delay_tail_max_steps = max(
            0, int(getattr(config, 'policy_action_delay_tail_max_steps', 0) or 0))
        if (self._policy_action_delay_tail_max_steps
                < self._policy_action_delay_tail_min_steps):
            self._policy_action_delay_tail_max_steps = (
                self._policy_action_delay_tail_min_steps)
        self._policy_action_delay_enabled = (
            self._policy_action_delay_prob > 0.0
            and self._policy_action_delay_max_steps > 0
        )
        self._last_fstep_count = 1
        self._last_raw_action_delay_ticks = [0] * n_cars
        self._last_action_stale_ticks = [0] * n_cars
        self._last_action_age_ticks = [0] * n_cars
        self._last_action_ready_missed = [0] * n_cars
        self._last_used_fallback_action = [0] * n_cars
        self._last_policy_action_delay_steps = [0] * n_cars
        self._last_policy_action_age_steps = [0] * n_cars
        self._last_policy_action_ready_missed = [0] * n_cars
        self._last_policy_action_used_fallback = [0] * n_cars
        self._last_policy_action_dropped_stale = [0] * n_cars
        self._prev_applied_deltas = [0.0] * n_cars
        self._prev_applied_accels = [0.0] * n_cars
        self._policy_action_pending = [[] for _ in range(n_cars)]
        self._policy_action_current_age_steps = [0] * n_cars
        self._policy_action_next_seq = [0] * n_cars
        self._policy_action_last_applied_seq = [-1] * n_cars
        self._raw_control_current = [
            self._make_control_record(
                steer=0.0, throttle=0.0, brake=1.0,
                raw_delta=0.0, accel_raw=0.0)
            for _ in range(n_cars)
        ]
        self._raw_control_current_age_ticks = [0] * n_cars
        self._raw_control_latest_ready = [None] * n_cars
        self._raw_control_latest_ready_age_ticks = [0] * n_cars
        self._raw_control_pending = [[] for _ in range(n_cars)]
        self._raw_tick_control_sequences = [[] for _ in range(n_cars)]
        self._raw_tick_control_delay_ticks = [0] * n_cars
        self._steer_delta_histories = [[0.0, 0.0, 0.0] for _ in range(n_cars)]
        self._accel_histories = [[0.0, 0.0, 0.0] for _ in range(n_cars)]
        self._prev_positions = [(0.0, 0.0)] * n_cars  # for swept SDF
        self._no_progress_counts = [0] * n_cars
        self._stuck_counts = [0] * n_cars
        self._off_track_counts = [0] * n_cars
        self._wall_contact_counts = [0] * n_cars
        self._last_track_sdfs = [0.0] * n_cars
        self._last_total_area_sdfs = [0.0] * n_cars
        # Per-episode ONSET counters (increment only on 0?? transition)
        self._wall_onset_counts_episode = [0] * n_cars
        self._off_track_onset_counts_episode = [0] * n_cars
        self._pos_stuck_anchors = [(0.0, 0.0)] * n_cars  # position at last check
        self._pos_stuck_timers = [0] * n_cars             # steps since last check
        self._last_total_progress_ms = [0.0] * n_cars
        self._last_progresses = [0.0] * n_cars
        self._last_cl_idxs = [0] * n_cars
        self._spawn_progresses = [0.0] * n_cars
        self._episode_counts = [0] * n_cars
        self._episode_rewards = [0.0] * n_cars
        self._episode_lengths = [0] * n_cars
        self._instance_step_count = 0
        self._instance_episode_length = 0
        self._inactive = [False] * n_cars
        self._frozen_obstacles = [False] * n_cars
        self._interaction_trackers = [dict() for _ in range(n_cars)]
        self._episode_dynamic_passes = [0] * n_cars
        self._episode_frozen_bypasses = [0] * n_cars
        self._last_collision_signatures = [''] * n_cars
        self._recent_collision_targets = [dict() for _ in range(n_cars)]
        self._latest_camera_frames = [None] * n_cars
        self._dead = False
        # Watchdog reconnect state (see try_reconnect)
        self._reconnect_attempts = 0
        self._permanent_dead = False
        self._last_reconnect_wall = 0.0
        cfg_obs = int(getattr(config, 'obs_dim', 0) or 0)
        self._use_lookahead5_obs = (
            cfg_obs == OBS_DIM_LOOKAHEAD5 or
            cfg_obs == MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5 or
            cfg_obs == SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5
        )

        # Multicar obs modes:
        # - legacy 655: raw opponent rel-pos/vel/accel
        # - mc4 phase1 609: 4-car relation-centric slots + global summary
        self._multicar_mode = None
        if config.obs_dim == FREESPACE_OBS_DIM:
            self._multicar_mode = 'freespace_703'
        elif config.obs_dim == MC7_DIRECT675_OBS_DIM:
            self._multicar_mode = 'mc7_direct_675'
        elif config.obs_dim == MC7_DIRECT657_OBS_DIM:
            self._multicar_mode = 'mc7_direct_657'
        elif config.obs_dim == MC7_DIRECT_OBS_DIM:
            self._multicar_mode = 'mc7_direct_645'
        elif config.obs_dim == MC7_PHASE1_OBS_DIM:
            self._multicar_mode = 'mc7_phase1_639'
        elif config.obs_dim == MC4_PHASE1_OBS_DIM:
            self._multicar_mode = 'mc4_phase1_609'
        elif config.obs_dim in (
                MULTIGHOST_FULL_OBS_DIM,
                MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
                SINGLE_GHOST_FULL_OBS_DIM,
                SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5):
            # Multi-ghost mode: ego obs + 126 ghost dims. For 1068, the ego
            # part uses the 5-rail total/road lookahead builder.
            # Must precede the legacy_655 fallback below since 708 > 655.
            self._multicar_mode = None
        elif config.obs_dim >= MULTICAR_OBS_DIM:
            self._multicar_mode = 'legacy_655'
        self._multicar = self._multicar_mode is not None
        self._mc7_spawn_template = str(
            getattr(config, 'mc7_spawn_template', 'phase1') or 'phase1')
        self._spawn_sampler = str(getattr(config, 'spawn_sampler', '') or '')
        self._manual_spawn_path = str(
            getattr(config, 'manual_spawn_path', '') or _SANGAM_MANUAL_SPAWN20_PATH)
        self._manual_spawn_extra_prob = float(
            getattr(config, 'manual_spawn_extra_prob', 0.0) or 0.0)
        self._spawn_yaw_jitter_deg = max(
            0.0, float(getattr(config, 'spawn_yaw_jitter_deg', 0.0) or 0.0))
        self._edge_spawn_prob = min(
            1.0, max(0.0, float(getattr(config, 'edge_spawn_prob', 0.0) or 0.0)))
        self._recovery_spawn_prob = min(
            1.0, max(0.0, float(getattr(config, 'recovery_spawn_prob', 0.0) or 0.0)))
        self._edge_spawn_lateral_jitter_m = max(
            0.0, float(getattr(config, 'edge_spawn_lateral_jitter_m', 0.6) or 0.6))
        self._recovery_spawn_min_outside_m = max(
            0.0, float(getattr(config, 'recovery_spawn_min_outside_m', 1.0) or 1.0))
        self._recovery_spawn_max_outside_m = max(
            self._recovery_spawn_min_outside_m,
            float(getattr(config, 'recovery_spawn_max_outside_m', 3.5) or 3.5))
        self._recovery_spawn_total_margin_m = max(
            0.0, float(getattr(config, 'recovery_spawn_total_margin_m', 0.5) or 0.5))
        self._recovery_spawn_max_attempts = max(
            1, int(getattr(config, 'recovery_spawn_max_attempts', 64) or 64))
        self._viewer_spawn_z_lift = float(
            getattr(config, 'viewer_spawn_z_lift', 0.2) or 0.2)
        self._viewer_spawn_rng = random.Random(
            int(np.random.randint(0, 2**31 - 1)))
        self._viewer_lane_targets_fn = None
        if self._mc7_spawn_template not in ('phase1', 'opponents', 'opponents_uniform'):
            self._mc7_spawn_template = 'phase1'
        if self._spawn_sampler == 'uniform_plus_manual_points_plus_recovery':
            if self._edge_spawn_prob <= 0.0 and self._recovery_spawn_prob <= 0.0:
                self._edge_spawn_prob = 0.10
                self._recovery_spawn_prob = 0.05
        if self._spawn_sampler in (
                'uniform_plus_manual_points',
                'uniform_plus_manual_points_plus_recovery'):
            self._manual_spawn_extra_prob = min(
                1.0, max(0.0, self._manual_spawn_extra_prob))
            if self._manual_spawn_extra_prob <= 0.0:
                point_count = len(_load_manual_spawn_points(self._manual_spawn_path))
                self._manual_spawn_extra_prob = point_count / float(100 + point_count)
        if (
            self._mc7_spawn_template == 'phase1'
            and self._multicar_mode == 'mc7_phase1_639'
            and self.n_cars == 7
            and getattr(config, 'opponent_policy', 'frozen') == 'centerline'
            and int(getattr(config, 'learner_car_idx', -1)) >= 0
        ):
            self._mc7_spawn_template = 'opponents'
        learner_car_idx = getattr(config, 'learner_car_idx', -1)
        self._learner_car_idx = -1 if learner_car_idx is None else int(learner_car_idx)
        # Ghost obstacle (virtual static car in obs+reward; no sim entity).
        # Requires BOTH explicit `ghost_enabled: true` in config AND the
        # obs_dim accommodating the ghost obs slots. obs_dim coincidence alone
        # is not enough - solo+slip_estimator also lands on obs_dim 590
        # without wanting a ghost.
        self._ghost_enabled = (
            bool(getattr(config, 'ghost_enabled', False))
            and cfg_obs in (582 + GHOST_OBS_DIM,
                            OBS_DIM_LOOKAHEAD5 + GHOST_OBS_DIM))
        self._ghost_w_collision = float(getattr(config, 'ghost_w_collision', 0.0))
        self._ghost_w_collision_kmh = float(
            getattr(config, 'ghost_w_collision_kmh', 0.005))
        self._ghost_w_passing = float(getattr(config, 'ghost_w_passing', 5.0))
        self._ghost_overlap_w_collision = float(
            getattr(config, 'ghost_overlap_w_collision', 0.0))
        self._ghost_overlap_w_collision_kmh = float(
            getattr(config, 'ghost_overlap_w_collision_kmh', 0.0))
        self._ghost_overlap_penalty_cap = float(
            getattr(config, 'ghost_overlap_penalty_cap', 0.0))
        self._ghost_manual_spawn_static_enabled = bool(
            getattr(config, 'ghost_manual_spawn_static_enabled', False))
        self._ghost_manual_spawn_static_require_pool = bool(
            getattr(config, 'ghost_manual_spawn_static_require_pool', True))
        self._ghost_manual_spawn_static_min_ahead_m = float(
            getattr(config, 'ghost_manual_spawn_static_min_ahead_m', 25.0))
        self._ghost_manual_spawn_static_max_ahead_m = float(
            getattr(config, 'ghost_manual_spawn_static_max_ahead_m', 45.0))
        self._ghost_static_rolling_enabled = bool(
            getattr(config, 'ghost_static_rolling_enabled', False))
        self._ghost_static_rolling_min_ahead_m = float(
            getattr(config, 'ghost_static_rolling_min_ahead_m',
                    getattr(config, 'ghost_static_rolling_ahead_m', 100.0)))
        self._ghost_static_rolling_max_ahead_m = float(
            getattr(config, 'ghost_static_rolling_max_ahead_m',
                    getattr(config, 'ghost_static_rolling_ahead_m', 100.0)))
        self._ghost_static_rolling_lateral_offset_m = float(
            getattr(config, 'ghost_static_rolling_lateral_offset_m', 0.0))
        self._ghost_static_rolling_log = bool(
            getattr(config, 'ghost_static_rolling_log', True))
        self._ghost_hit_radius_m = float(getattr(config, 'ghost_hit_radius_m', 3.0))
        self._ghost_min_ahead_m = float(getattr(config, 'ghost_min_ahead_m', 15.0))
        self._ghost_max_ahead_m = float(getattr(config, 'ghost_max_ahead_m', 60.0))
        self._ghost_fps = float(getattr(config, 'sim_fps', 30) or 30)
        self._ghost_min_lap_seconds = float(
            getattr(config, 'ghost_min_lap_seconds', 70.0))
        self._ghost_use_obb = bool(getattr(config, 'ghost_use_obb', True))
        self._ghost_car_length_m = float(
            getattr(config, 'ghost_car_length_m', 3.929))
        self._ghost_car_width_m = float(
            getattr(config, 'ghost_car_width_m', 1.703))
        self._ghost_use_global_pool = bool(
            getattr(config, 'ghost_use_global_pool', True))
        self._ghost_own_pool_weight = float(
            getattr(config, 'ghost_own_pool_weight', 0.3))
        self._ghost_cooldown_steps = int(
            getattr(config, 'ghost_cooldown_steps', 50))
        self._ghost_lateral_offset_m = float(
            getattr(config, 'ghost_lateral_offset_m', 0.0))
        # Dynamic ghost knobs
        self._ghost_use_dynamic = bool(
            getattr(config, 'ghost_use_dynamic', False))
        # Multi-ghost: velocity factor (fraction of cached lap's local speed).
        # Single-ghost (1v0) still uses absolute kmh range below.
        self._ghost_velocity_min_mps = float(
            getattr(config, 'ghost_velocity_min_kmh', 40.0)) / 3.6
        self._ghost_velocity_max_mps = float(
            getattr(config, 'ghost_velocity_max_kmh', 100.0)) / 3.6
        self._ghost_velocity_factor_min = float(
            getattr(config, 'ghost_velocity_factor_min', 0.5))
        self._ghost_velocity_factor_max = float(
            getattr(config, 'ghost_velocity_factor_max', 1.0))
        self._ghost_max_lifetime_steps = int(
            getattr(config, 'ghost_max_lifetime_steps', 300))
        # Physical brake-override after ghost collision (paper Lee 2025
        # parity). 0 = disabled.
        self._ghost_collision_brake_steps = int(
            getattr(config, 'ghost_collision_brake_steps', 0))
        self._ghost_brake_remaining = [0] * self.n_cars
        if self._ghost_enabled:
            global _ghost_disk_cache_configured
            if not _ghost_disk_cache_configured:
                _ghost_disk_cache_configured = True
                cache_enabled = bool(
                    getattr(config, 'ghost_lap_cache_enabled', True))
                cache_dir = (
                    getattr(config, 'ghost_lap_cache_dir',
                            'data/ghost_lap_cache')
                    if cache_enabled else None)
                pool_size = int(
                    getattr(config, 'ghost_global_pool_size', 100))
                load_n = int(
                    getattr(config, 'ghost_lap_cache_load_n', pool_size))
                n_loaded = _configure_ghost_disk_cache(
                    cache_dir, load_n=load_n, pool_size=pool_size)
                print(f'[GhostCache] dir={cache_dir} pool_size={pool_size} '
                      f'loaded={n_loaded} laps', flush=True)
            self._ghost = GhostState(
                track_length_m=float(self._geo.total_length),
                hit_radius_m=self._ghost_hit_radius_m,
                min_ahead_m=self._ghost_min_ahead_m,
                max_ahead_m=self._ghost_max_ahead_m,
                fps=self._ghost_fps,
                min_lap_seconds=self._ghost_min_lap_seconds,
                use_obb=self._ghost_use_obb,
                car_length_m=self._ghost_car_length_m,
                car_width_m=self._ghost_car_width_m,
                use_global_pool=self._ghost_use_global_pool,
                own_pool_weight=self._ghost_own_pool_weight,
                cooldown_steps=self._ghost_cooldown_steps,
                lateral_offset_m=self._ghost_lateral_offset_m,
                use_dynamic=self._ghost_use_dynamic,
                velocity_min_mps=self._ghost_velocity_min_mps,
                velocity_max_mps=self._ghost_velocity_max_mps,
                max_lifetime_steps=self._ghost_max_lifetime_steps,
            )
        else:
            self._ghost = None

        # ?? Multi-ghost 1vN (parallel to _ghost; mutually exclusive by obs_dim) ??
        # Auto-enabled when obs_dim is a supported multi-ghost full obs dim.
        self._multighost_enabled = cfg_obs in (
            MULTIGHOST_FULL_OBS_DIM,
            MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5,
            SINGLE_GHOST_FULL_OBS_DIM,
            SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
        )
        self._multighost_single_slot_obs = cfg_obs in (
            SINGLE_GHOST_FULL_OBS_DIM,
            SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5,
        )
        # Real-car ghost layout: 1vN with multiple physical MORAI vehicles per
        # instance. Slots are filled from real opponent vinfos via
        # build_realcar_ghost_obs() instead of the lap-recording simulator.
        # Enabled when n_cars > 1 AND obs_dim == 708.
        self._multighost_realcar_mode = bool(
            self._multighost_enabled and int(n_cars) > 1)
        self._ghost_radius_factor_s = float(
            getattr(config, 'ghost_radius_factor_s', 5.0))
        self._ghost_radius_floor_m = float(
            getattr(config, 'ghost_radius_floor_m', 50.0))
        if self._multighost_enabled and self._ghost_enabled:
            raise ValueError(
                'Cannot enable both single-ghost and multi-ghost (obs_dim conflict). '
                f'obs_dim={cfg_obs}: pick one of {582 + GHOST_OBS_DIM}/'
                f'{OBS_DIM_LOOKAHEAD5 + GHOST_OBS_DIM} (single) or '
                f'{SINGLE_GHOST_FULL_OBS_DIM}/'
                f'{SINGLE_GHOST_FULL_OBS_DIM_LOOKAHEAD5} (single-slot) or '
                f'{MULTIGHOST_FULL_OBS_DIM}/'
                f'{MULTIGHOST_FULL_OBS_DIM_LOOKAHEAD5} (multi-1vN).')
        # Matchup config - N ghosts active per episode, sampled at reset.
        # Default 1v0~1v9 uniform.
        self._multighost_max_n = int(getattr(config, 'n_ghosts_per_env_max', 9))
        self._multighost_n_min = int(getattr(config, 'multighost_n_min', 0))
        # Domain-randomization mask for vision-transition robustness.
        self._multighost_dim_mask_prob = float(
            getattr(config, 'ghost_obs_dim_mask_prob', 0.0))
        if self._multighost_enabled:
            # global _ghost_disk_cache_configured already declared above in single-ghost block
            if not _ghost_disk_cache_configured:
                _ghost_disk_cache_configured = True
                cache_enabled = bool(
                    getattr(config, 'ghost_lap_cache_enabled', True))
                cache_dir = (
                    getattr(config, 'ghost_lap_cache_dir',
                            'data/ghost_lap_cache')
                    if cache_enabled else None)
                pool_size = int(
                    getattr(config, 'ghost_global_pool_size', 100))
                load_n = int(
                    getattr(config, 'ghost_lap_cache_load_n', pool_size))
                n_loaded = _configure_ghost_disk_cache(
                    cache_dir, load_n=load_n, pool_size=pool_size)
                print(f'[MultiGhostCache] dir={cache_dir} pool_size={pool_size} '
                      f'loaded={n_loaded} laps', flush=True)
            self._multighost = MultiGhostState(
                track_length_m=float(self._geo.total_length),
                n_slots=int(getattr(config, 'ghost_n_slots', MULTIGHOST_N_SLOTS)),
                fps=self._ghost_fps,
                min_lap_seconds=self._ghost_min_lap_seconds,
                use_obb=self._ghost_use_obb,
                car_length_m=self._ghost_car_length_m,
                car_width_m=self._ghost_car_width_m,
                use_global_pool=self._ghost_use_global_pool,
                own_pool_weight=self._ghost_own_pool_weight,
                lateral_offset_m=self._ghost_lateral_offset_m,
                radius_factor_s=float(
                    getattr(config, 'ghost_radius_factor_s', 5.0)),
                radius_floor_m=float(
                    getattr(config, 'ghost_radius_floor_m', 50.0)),
                teleport_min_factor=float(
                    getattr(config, 'ghost_teleport_min_factor', 0.5)),
                teleport_max_factor=float(
                    getattr(config, 'ghost_teleport_max_factor', 1.0)),
                per_slot_cooldown_steps=int(
                    getattr(config, 'ghost_per_slot_cooldown_steps', 30)),
                max_lifetime_steps=self._ghost_max_lifetime_steps,
                velocity_factor_min=self._ghost_velocity_factor_min,
                velocity_factor_max=self._ghost_velocity_factor_max,
                use_dynamic=bool(getattr(config, 'ghost_use_dynamic', True)),
            )
            print(f'[MultiGhost] enabled - n_slots={self._multighost.n_slots} '
                  f'max_n={self._multighost_max_n} '
                  f'mask_prob={self._multighost_dim_mask_prob} '
                  f'velocity_factor=[{self._ghost_velocity_factor_min:.2f}, '
                  f'{self._ghost_velocity_factor_max:.2f}]',
                  flush=True)
        else:
            self._multighost = None
        self._task_mode = str(getattr(config, 'task_mode', '') or '')
        self._static_task_enabled = (
            self._task_mode in ('static_obstacle_pass', 'rolling_static_obstacle_pass')
            and self.n_cars == 7
            and self._learner_car_idx == 0
        )
        self._rolling_static_task_enabled = (
            self._task_mode == 'rolling_static_obstacle_pass'
            and self._static_task_enabled
        )
        self._static_pass_margin_m = float(
            getattr(config, 'static_obstacle_pass_margin_m', 5.0) or 5.0)
        self._static_stabilization_steps = int(
            getattr(config, 'static_stabilization_steps', 10) or 10)
        if self._rolling_static_task_enabled:
            self._static_layout_cfg = RollingStaticObstacleLayoutConfig(
                obstacle_count=max(self.n_cars - 1, 0),
                first_ahead_m_min=float(
                    getattr(config, 'static_rolling_first_ahead_m_min', 120.0) or 120.0),
                first_ahead_m_max=float(
                    getattr(config, 'static_rolling_first_ahead_m_max', 220.0) or 220.0),
                gap_m_min=float(
                    getattr(config, 'static_rolling_gap_m_min', 70.0) or 70.0),
                gap_m_max=float(
                    getattr(config, 'static_rolling_gap_m_max', 130.0) or 130.0),
                respawn_gap_m_min=float(
                    getattr(config, 'static_rolling_respawn_gap_m_min', 90.0) or 90.0),
                respawn_gap_m_max=float(
                    getattr(config, 'static_rolling_respawn_gap_m_max', 160.0) or 160.0),
                side_offset_m=float(
                    getattr(config, 'static_rolling_side_offset_m', 1.0) or 1.0),
            )
        else:
            self._static_layout_cfg = StaticObstacleLayoutConfig(
                obstacle_count=max(self.n_cars - 1, 0))
        self._static_layout_seed = None
        self._static_layout = None
        self._static_stabilize_remaining = 0
        self._static_pass_count = 0
        self._static_obstacle_progress_m = {}
        self._static_obstacle_target_total_ms = {}
        self._static_obstacle_lateral_offsets = {}
        self._static_spawn_progress_m = 0.0
        self._static_passed = {}
        self._static_passed_ids = []
        self._static_last_passed_obstacle_id = -1
        self._static_failed_obstacle_id = -1

        self._lap_limit = float(getattr(config, 'lap_limit', 0.0) or 0.0)
        lap_limit_car_idx = getattr(config, 'lap_limit_car_idx', -1)
        self._lap_limit_car_idx = -1 if lap_limit_car_idx is None else int(lap_limit_car_idx)

        # Freeze detection: sim stops advancing but broadcasts stale VehicleInfo
        self._freeze_count = 0
        self._freeze_threshold = 200  # raised: let stuck_speed/stuck_pos handle stationary cars first
        self._last_vinfo_fingerprint = None

        # Periodic restart: recover stuck cars by resetting instance
        self._total_step_count = 0
        self._restart_interval = 0  # disabled - inactive + all_stuck handles recovery

    def _shared_step_count(self, c):
        return self._instance_step_count if self.n_cars > 1 else self._step_counts[c]

    def _shared_episode_length(self, c):
        return self._instance_episode_length if self.n_cars > 1 else self._episode_lengths[c]

    def _hard_oob_sdf_value(self, track_sdf, total_area_sdf):
        if (self._hard_out_of_bounds_source == 'total_area'
                and self._geo.has_total_area_polygon):
            return float(total_area_sdf)
        return float(track_sdf)

    def _apply_area_reward_shaping(self, c, reward, reward_info, off_course,
                                   track_sdf, total_area_sdf, speed_ms):
        """Yongin-style two-boundary reward shaping.

        Road-area exit stays recoverable, but moving back toward the road is
        rewarded and moving deeper out is penalized. Exiting the optional
        total/recovery area gets an additional hard penalty.
        """
        if reward_info is None:
            reward_info = {}
        has_total = self._geo.has_total_area_polygon
        outside_total = bool(has_total and total_area_sdf <= 0.0)

        r_road_exit = 0.0
        r_recovery = 0.0
        r_total_exit = 0.0

        if off_course and self._reward_road_exit_step_penalty > 0.0:
            r_road_exit = -self._reward_road_exit_step_penalty

        if (off_course and not outside_total
                and self._reward_recovery_sdf_weight != 0.0):
            prev_sdf = float(self._last_track_sdfs[c])
            delta = float(track_sdf) - prev_sdf
            cap = max(0.0, float(self._reward_recovery_sdf_delta_cap))
            if cap > 0.0:
                delta = max(-cap, min(cap, delta))
            r_recovery = self._reward_recovery_sdf_weight * delta

        if outside_total:
            depth = max(0.0, -float(total_area_sdf))
            r_total_exit = -(
                self._reward_total_exit_step_penalty
                + self._reward_total_exit_speed_weight * abs(float(speed_ms))
                + self._reward_total_exit_depth_weight * depth
            )

        shaped = r_road_exit + r_recovery + r_total_exit
        if shaped != 0.0:
            reward += shaped
        reward_info['r_road_exit'] = float(r_road_exit)
        reward_info['r_recovery'] = float(r_recovery)
        reward_info['r_total_exit'] = float(r_total_exit)
        reward_info['track_sdf'] = float(track_sdf)
        reward_info['total_area_sdf'] = float(total_area_sdf)
        reward_info['outside_total_area'] = bool(outside_total)
        return reward, reward_info, outside_total

    def _reset_instance_episode_counters(self):
        self._instance_step_count = 0
        self._instance_episode_length = 0

    def _teleport_to_parking(self, car_idx):
        """Teleport dead car to parking lot so it doesn't obstruct others."""
        spot = (self.instance_id * self.n_cars + car_idx) % 20
        x = self.PARKING_BASE_X + (spot % self.PARKING_COLS) * self.PARKING_SPACING
        y = self.PARKING_BASE_Y + (spot // self.PARKING_COLS) * self.PARKING_SPACING
        # Send teleport multiple times for reliability
        for _ in range(3):
            self._send_transform(
                car_idx, x, y, self.PARKING_Z, 0.0, 0.0, 0.0, 0.0)
        # Brake once to prevent rolling
        self._manuals[car_idx].send(throttle=0.0, brake=1.0, steering=0.0)

    def _send_transform(self, car_idx, x, y, z,
                        roll=0.0, pitch=0.0, yaw=0.0, steer=0.0):
        """Send transform via TCP 0x1303 (NativeFstepClient.transform_by_id).
        Falls back to UDP TransformControlSender on TCP failure.

        v2.1 sim wire schema is 7횞float32 + 1횞float64 (speed) - the trailing
        speed field is the protocol change vs v1.79 that caused the previous
        timeout. Rotation slots use standard (roll, pitch, yaw) order; the
        v1.78 ``yaw?뭨ot_y`` hack is no longer needed (v2.1 reads yaw from
        rot_z as expected).
        """
        entity_id = self._entity_ids[car_idx] if 0 <= car_idx < len(self._entity_ids) else None
        if entity_id and self._fstep.connected:
            try:
                self._fstep.transform_by_id(
                    entity_id, x, y, z,
                    roll=roll, pitch=pitch, yaw=yaw,
                    steer_angle=steer,
                )
                return
            except Exception as e:
                print(f'[Inst{self._instance_slot}] TCP teleport failed for {entity_id}: {e}; '
                      f'falling back to UDP TransformControl', flush=True)
        self._transforms[car_idx].send(x, y, z, roll, pitch, yaw, steer)

    def _random_spawn_coords(self):
        """Pick random straight-section spawn and return (x, y, z, h) dict."""
        lo, hi = self.SPAWN_RANGES[np.random.randint(len(self.SPAWN_RANGES))]
        progress = np.random.uniform(lo, hi)
        return self._coords_at_progress(
            progress, yaw_offset_deg=self._sample_spawn_yaw_jitter_deg())

    def _sample_spawn_yaw_jitter_deg(self):
        if self._spawn_yaw_jitter_deg <= 0.0:
            return 0.0
        return float(np.random.uniform(
            -self._spawn_yaw_jitter_deg, self._spawn_yaw_jitter_deg))

    def _manual_spawn_point_coords(self, point):
        x = float(point['x'])
        y = float(point['y'])
        z = float(point['z'])
        yaw_deg = float(point.get('yaw_deg', 0.0))
        progress = float(self._geo.get_track_progress(x, y))
        return {
            'x': x,
            'y': y,
            'z': z,
            'h': math.radians(yaw_deg),
            'progress': progress,
            'manual_spawn_id': int(point.get('id', -1)),
            'manual_spawn_name': str(point.get('name', '')),
            'manual_spawn_zone': str(point.get('zone', '')),
        }

    def _manual_spawn_coords(self):
        """Pick one of the user-provided start/pit-in spawn points."""
        points = _load_manual_spawn_points(self._manual_spawn_path)
        point = points[int(np.random.randint(len(points)))]
        return self._manual_spawn_point_coords(point)

    def _uniform_plus_manual_spawn_coords(self):
        special = self._sample_edge_or_recovery_spawn_coords()
        if special is not None:
            return special
        if np.random.rand() < self._manual_spawn_extra_prob:
            return self._manual_spawn_coords()
        return self._random_spawn_coords()

    def _sample_edge_or_recovery_spawn_coords(self):
        """Sample a recoverable difficult spawn near or just outside road edge."""
        if (self._edge_spawn_prob <= 0.0 and self._recovery_spawn_prob <= 0.0):
            return None
        r = float(np.random.rand())
        if r < self._recovery_spawn_prob:
            return self._sample_road_boundary_spawn_coords('recovery')
        if r < self._recovery_spawn_prob + self._edge_spawn_prob:
            return self._sample_road_boundary_spawn_coords('edge')
        return None

    def _sample_road_boundary_spawn_coords(self, kind):
        attempts = int(self._recovery_spawn_max_attempts)
        for _ in range(max(1, attempts)):
            lo, hi = self.SPAWN_RANGES[np.random.randint(len(self.SPAWN_RANGES))]
            progress = float(np.random.uniform(lo, hi) % 1.0)
            yaw_offset = self._sample_spawn_yaw_jitter_deg()
            base = self._coords_at_progress(progress, yaw_offset_deg=yaw_offset)
            road_half = float(self._geo.get_local_half_width(base['x'], base['y']))
            side = -1.0 if np.random.rand() < 0.5 else 1.0
            if kind == 'recovery':
                outside_m = float(np.random.uniform(
                    self._recovery_spawn_min_outside_m,
                    self._recovery_spawn_max_outside_m))
            else:
                outside_m = float(np.random.uniform(
                    -self._edge_spawn_lateral_jitter_m,
                    self._edge_spawn_lateral_jitter_m))
            lateral = side * (road_half + outside_m)
            target = self._coords_at_progress(
                progress,
                lateral_offset_m=lateral,
                yaw_offset_deg=yaw_offset,
            )
            yaw_deg = math.degrees(float(target['h']))
            road_sdfs = self._geo.get_wheel_sdfs(target['x'], target['y'], yaw_deg)
            total_sdfs = self._geo.get_total_area_wheel_sdfs(
                target['x'], target['y'], yaw_deg)
            road_wheels_out = int(np.count_nonzero(road_sdfs <= 0.0))
            total_wheels_out = int(np.count_nonzero(total_sdfs <= 0.0))
            total_margin = float(np.min(total_sdfs))
            if total_wheels_out > 0 or total_margin < self._recovery_spawn_total_margin_m:
                continue
            if kind == 'recovery':
                if road_wheels_out < 4:
                    continue
            elif not (0 < road_wheels_out < 4):
                continue
            target['spawn_source'] = f'{kind}_road_boundary'
            target['spawn_lateral_offset_m'] = float(lateral)
            target['spawn_road_wheels_out'] = int(road_wheels_out)
            target['spawn_total_margin_m'] = float(total_margin)
            return target
        return None

    def _uniform_plus_manual_scene_targets(self, car_indices=None):
        indices = list(range(self.n_cars)) if car_indices is None else [
            int(c) for c in car_indices
        ]
        if np.random.rand() < self._manual_spawn_extra_prob:
            return self._manual_spawn_scene_targets(indices)
        if self.n_cars == 2 and set(indices) == {0, 1}:
            target0 = self._random_spawn_coords()
            prog0 = float(target0.get('progress', 0.0))
            target1 = self._coords_at_progress(
                (prog0 + 0.5) % 1.0,
                yaw_offset_deg=self._sample_spawn_yaw_jitter_deg())
            return {0: target0, 1: target1}
        return {car_idx: self._random_spawn_coords() for car_idx in sorted(indices)}

    def _manual_spawn_scene_targets(self, car_indices=None):
        indices = list(range(self.n_cars)) if car_indices is None else [
            int(c) for c in car_indices
        ]
        indices = sorted(indices)
        if len(indices) <= 1:
            return {indices[0]: self._manual_spawn_coords()}

        points = _load_manual_spawn_points(self._manual_spawn_path)
        by_zone = {}
        for order, point in enumerate(points):
            p = dict(point)
            p['_manual_order'] = order
            zone = str(p.get('zone', ''))
            by_zone.setdefault(zone, []).append(p)
        zones = [
            zone for zone, zone_points in by_zone.items()
            if len(zone_points) >= len(indices)
        ]
        if not zones:
            raise ValueError(
                f'manual spawn path {self._manual_spawn_path!r} has no zone '
                f'with {len(indices)} points')
        zone = zones[int(np.random.randint(len(zones)))]
        zone_points = sorted(
            by_zone[zone],
            key=lambda p: (int(p.get('id', p.get('_manual_order', 0))),
                           str(p.get('name', '')),
                           int(p.get('_manual_order', 0))),
        )
        return {
            car_idx: self._manual_spawn_point_coords(point)
            for car_idx, point in zip(indices, zone_points)
        }

    def _nearest_manual_spawn_point(self, x, y, max_dist_m=8.0):
        best = None
        best_d = float('inf')
        for point in _load_manual_spawn_points(self._manual_spawn_path):
            dx = float(point['x']) - float(x)
            dy = float(point['y']) - float(y)
            d = math.hypot(dx, dy)
            if d < best_d:
                best = point
                best_d = d
        if best is None or best_d > float(max_dist_m):
            return None
        return dict(best)

    @staticmethod
    def _route_pose_at_arc(centerline, centerline_3d, cumlen, arc_m,
                           closed_loop=True):
        if centerline is None or cumlen is None or len(centerline) < 2:
            return None
        total = float(cumlen[-1])
        if total <= 1e-6:
            return None
        if closed_loop:
            arc = float(arc_m) % total
        else:
            arc = max(0.0, min(float(arc_m), total))
        idx = int(np.searchsorted(cumlen, arc, side='right') - 1)
        idx = max(0, min(idx, len(centerline) - 2))
        next_idx = idx + 1
        seg_len = float(cumlen[next_idx] - cumlen[idx])
        f = 0.0 if seg_len <= 1e-6 else (arc - float(cumlen[idx])) / seg_len
        f = max(0.0, min(float(f), 1.0))
        pts3 = centerline_3d if centerline_3d is not None else centerline
        p1 = pts3[idx]
        p2 = pts3[next_idx]
        x = float(p1[0] + f * (p2[0] - p1[0]))
        y = float(p1[1] + f * (p2[1] - p1[1]))
        z = float(p1[2] + f * (p2[2] - p1[2])) if len(p1) >= 3 else 0.0
        yaw = math.atan2(
            float(centerline[next_idx, 1] - centerline[idx, 1]),
            float(centerline[next_idx, 0] - centerline[idx, 0]))
        progress = float((idx + f) / max(len(centerline), 1))
        return {
            'x': x,
            'y': y,
            'z': z,
            'yaw': yaw,
            'progress': progress % 1.0,
        }

    def _main_route_pose_ahead(self, x, y, ahead_m):
        geo = self._geo
        if geo._centerline_tree is None or geo._centerline_cumlen is None:
            return None
        _, idx = geo._centerline_tree.query([float(x), float(y)])
        idx = int(idx)
        start_arc = float(geo._centerline_cumlen[idx])
        return self._route_pose_at_arc(
            geo._centerline, geo._centerline_3d, geo._centerline_cumlen,
            start_arc + float(ahead_m), closed_loop=True)

    def _pitin_route_pose_ahead(self, x, y, ahead_m):
        geo = self._geo
        if (geo._pitin_centerline_tree is None
                or geo._pitin_centerline_cumlen is None):
            return None
        _, pit_idx = geo._pitin_centerline_tree.query([float(x), float(y)])
        pit_idx = int(pit_idx)
        pit_start = float(geo._pitin_centerline_cumlen[pit_idx])
        target_arc = pit_start + float(ahead_m)
        pit_total = float(geo._pitin_centerline_cumlen[-1])
        if target_arc <= pit_total:
            pose = self._route_pose_at_arc(
                geo._pitin_centerline,
                geo._pitin_centerline_3d,
                geo._pitin_centerline_cumlen,
                target_arc,
                closed_loop=False)
            if pose is not None:
                pose['progress'] = float(geo.get_track_progress(pose['x'], pose['y']))
            return pose
        if geo._centerline_cumlen is None or geo._centerline_tree is None:
            return None
        exit_idx = int(geo._pitin_exit_main_idx)
        main_start = float(geo._centerline_cumlen[exit_idx])
        return self._route_pose_at_arc(
            geo._centerline, geo._centerline_3d, geo._centerline_cumlen,
            main_start + (target_arc - pit_total), closed_loop=True)

    def _manual_spawn_lateral_offset(self, spawn_point):
        zone = str(spawn_point.get('zone', '') or '')
        x = float(spawn_point['x'])
        y = float(spawn_point['y'])
        if zone == 'pitin' and self._geo._pitin_centerline_tree is not None:
            return float(self._geo._signed_lateral_offset_on_route(
                x, y, self._geo._pitin_centerline,
                self._geo._pitin_centerline_tree,
                closed_loop=False))
        if self._geo._centerline_tree is not None:
            return float(self._geo._signed_lateral_offset_on_route(
                x, y, self._geo._centerline,
                self._geo._centerline_tree,
                closed_loop=True))
        return 0.0

    @staticmethod
    def _apply_lateral_offset_to_route_pose(pose, lateral_offset_m):
        if pose is None:
            return None
        out = dict(pose)
        yaw = float(out.get('yaw', 0.0))
        offset = float(lateral_offset_m)
        out['x'] = float(out['x']) + offset * -math.sin(yaw)
        out['y'] = float(out['y']) + offset * math.cos(yaw)
        out['lateral_offset'] = offset
        return out

    def _sample_manual_static_ghost_pose(self, spawn_point):
        if not spawn_point:
            return None
        lo = max(0.0, float(self._ghost_manual_spawn_static_min_ahead_m))
        hi = max(lo, float(self._ghost_manual_spawn_static_max_ahead_m))
        ahead_m = random.uniform(lo, hi)
        zone = str(spawn_point.get('zone', '') or '')
        spawn_lateral = self._manual_spawn_lateral_offset(spawn_point)
        if zone == 'pitin':
            pose = self._pitin_route_pose_ahead(
                float(spawn_point['x']), float(spawn_point['y']), ahead_m)
        else:
            pose = self._main_route_pose_ahead(
                float(spawn_point['x']), float(spawn_point['y']), ahead_m)
        pose = self._apply_lateral_offset_to_route_pose(pose, spawn_lateral)
        if pose is None:
            return None
        pose['progress'] = float(self._geo.get_track_progress(pose['x'], pose['y']))
        pose['ahead_m'] = float(ahead_m)
        pose['spawn_name'] = str(spawn_point.get('name', ''))
        pose['spawn_zone'] = zone
        return pose

    def _sample_rolling_static_ghost_pose(self, vinfo):
        lo = max(0.0, float(self._ghost_static_rolling_min_ahead_m))
        hi = max(lo, float(self._ghost_static_rolling_max_ahead_m))
        ahead_m = random.uniform(lo, hi)
        pose = self._main_route_pose_ahead(
            float(vinfo['x']), float(vinfo['y']), ahead_m)
        pose = self._apply_lateral_offset_to_route_pose(
            pose, self._ghost_static_rolling_lateral_offset_m)
        if pose is None:
            return None
        pose['progress'] = float(self._geo.get_track_progress(pose['x'], pose['y']))
        pose['ahead_m'] = float(ahead_m)
        return pose

    def _multighost_alive_count(self):
        mg = getattr(self, '_multighost', None)
        if mg is None:
            return 0
        count = 0
        for slot in getattr(mg, 'slots', []) or []:
            if (getattr(slot, 'active', False)
                    and getattr(slot, 'ghost_x', None) is not None
                    and getattr(slot, 'ghost_y', None) is not None):
                count += 1
        return count

    def _seed_rolling_static_ghost_ahead_if_ready(self, c, vinfo, reason=''):
        if not self._ghost_static_rolling_enabled:
            return False
        if self._multighost is None:
            return False
        if self._learner_car_idx >= 0 and c != self._learner_car_idx:
            return False
        if self._multighost.n_active <= 0:
            return False
        pose = self._sample_rolling_static_ghost_pose(vinfo)
        if pose is None:
            return False
        seeded = self._multighost.seed_static_ghost(
            pose['x'], pose['y'], pose['yaw'], pose['progress'],
            pose.get('lateral_offset', 0.0))
        if seeded and self._ghost_static_rolling_log and self._instance_slot == 0:
            print(
                f'[MultiGhost inst=0] ROLLING_STATIC_GHOST ' 
                f'reason={reason} ahead={pose.get("ahead_m", 0.0):.1f}m ' 
                f'prog={pose["progress"]:.3f}',
                flush=True)
        return seeded

    def _multighost_has_lap_source(self):
        if self._multighost is None:
            return False
        if self._multighost.clean_lap_pool:
            return True
        if self._multighost.use_global_pool:
            try:
                from morai_rl import ghost as _ghost_module
                return len(_ghost_module._global_lap_pool) > 0
            except Exception:
                return False
        return False

    def _seed_manual_spawn_static_ghost_if_ready(self, c, vinfo):
        if not self._ghost_manual_spawn_static_enabled:
            return False
        if self._multighost is None or not self._use_manual_spawn_points():
            return False
        if self._learner_car_idx >= 0 and c != self._learner_car_idx:
            return False
        if self._multighost.n_active <= 0:
            return False
        if (self._ghost_manual_spawn_static_require_pool
                and not self._multighost_has_lap_source()):
            return False
        spawn_point = self._nearest_manual_spawn_point(
            float(vinfo['x']), float(vinfo['y']))
        pose = self._sample_manual_static_ghost_pose(spawn_point)
        if pose is None:
            return False
        seeded = self._multighost.seed_static_ghost(
            pose['x'], pose['y'], pose['yaw'], pose['progress'],
            pose.get('lateral_offset', 0.0))
        if seeded and self._instance_slot == 0:
            print(
                f'[MultiGhost inst=0] STATIC_SPAWN_GHOST '
                f'from={pose.get("spawn_name", "")} '
                f'zone={pose.get("spawn_zone", "")} '
                f'ahead={pose.get("ahead_m", 0.0):.1f}m '
                f'prog={pose["progress"]:.3f}',
                flush=True)
        return seeded

    def _coords_at_progress(self, progress, lateral_offset_m=0.0, yaw_offset_deg=0.0):
        """Return track-aligned world target for a progress value."""
        n = self._geo.num_centerline_points
        idx = int(progress * n) % n
        pt = self._geo._centerline[idx]
        next_pt = self._geo._centerline[(idx + 1) % n]
        dx = float(next_pt[0] - pt[0])
        dy = float(next_pt[1] - pt[1])
        h = math.atan2(dy, dx)
        nx = -math.sin(h)
        ny = math.cos(h)
        cl_z = float(self._geo._centerline_3d[idx, 2]) if self._geo._centerline_3d is not None else 3.0
        return {
            'x': float(pt[0] + nx * lateral_offset_m),
            'y': float(pt[1] + ny * lateral_offset_m),
            'z': cl_z + 0.5,
            'h': h + math.radians(yaw_offset_deg),
            'progress': float(progress % 1.0),
        }

    def _set_progress_hint(self, c, progress):
        n = max(int(self._geo.num_centerline_points), 1)
        progress = float(progress) % 1.0
        self._last_progresses[c] = progress
        self._last_cl_idxs[c] = int(progress * n) % n

    def _clear_pairwise_reward_history(self):
        if self.n_cars <= 1:
            return
        for reward in self._rewards:
            if hasattr(reward, 'clear_multicar_history'):
                reward.clear_multicar_history()

    @staticmethod
    def _wrap_angle_deg(delta_deg):
        """Wrap an angle delta to [-180, 180]."""
        delta_deg = float(delta_deg)
        while delta_deg > 180.0:
            delta_deg -= 360.0
        while delta_deg < -180.0:
            delta_deg += 360.0
        return delta_deg

    def _sample_phase1_initial_spawn_targets(self):
        """Sample a stable 4-car wide-spread phase1 cluster on the long straight."""
        base_lo, base_hi = self.PHASE1_INITIAL_BASE_RANGES[
            np.random.randint(len(self.PHASE1_INITIAL_BASE_RANGES))
        ]
        base_progress = np.random.uniform(base_lo, base_hi)
        targets = {}
        for c in range(self.n_cars):
            progress = (base_progress + c * self.PHASE1_INITIAL_GAP) % 1.0
            targets[c] = self._coords_at_progress(
                progress, lateral_offset_m=0.0, yaw_offset_deg=0.0)
        return targets

    def _sample_static_obstacle_targets(self):
        layout_seed = int(np.random.randint(1, 2**31 - 1))
        layout = sample_static_obstacle_layout(layout_seed, self._static_layout_cfg)
        self._static_layout_seed = layout_seed
        self._static_stabilize_remaining = int(self._static_stabilization_steps)
        self._static_pass_count = 0
        self._static_last_passed_obstacle_id = -1
        self._static_failed_obstacle_id = -1
        self._static_passed = {
            int(item['car_idx']): False for item in layout.get('obstacles', [])
        }
        self._static_passed_ids = []
        self._static_obstacle_target_total_ms = {}
        self._static_obstacle_lateral_offsets = {}
        self._static_obstacle_progress_m = {
            int(item['car_idx']): float(item.get('track_progress', 0.0)) * self._geo.total_length
            for item in layout.get('obstacles', [])
        }

        targets = {}
        learner = layout['learner']
        self._static_spawn_progress_m = float(learner['track_progress']) * self._geo.total_length
        learner_target = self._coords_at_progress(
            float(learner['track_progress']),
            lateral_offset_m=float(learner.get('lateral_offset_m', learner.get('lateral_offset', 0.0))),
            yaw_offset_deg=0.0,
        )
        targets[0] = learner_target
        learner['x'] = float(learner_target['x'])
        learner['y'] = float(learner_target['y'])
        learner['z'] = float(learner_target['z'])
        learner['heading_rad'] = float(learner_target['h'])
        for item in layout.get('obstacles', []):
            car_idx = int(item['car_idx'])
            obstacle_target = self._coords_at_progress(
                float(item['track_progress']),
                lateral_offset_m=float(item.get('lateral_offset_m', item.get('lateral_offset', 0.0))),
                yaw_offset_deg=0.0,
            )
            targets[car_idx] = obstacle_target
            item['x'] = float(obstacle_target['x'])
            item['y'] = float(obstacle_target['y'])
            item['z'] = float(obstacle_target['z'])
            item['heading_rad'] = float(obstacle_target['h'])
        self._static_layout = layout
        return targets

    def _sample_static_task_targets(self):
        if self._rolling_static_task_enabled:
            return self._sample_rolling_static_obstacle_targets()
        return self._sample_static_obstacle_targets()

    def _sample_rolling_lane_offset(self):
        lateral = float(np.random.choice([
            -float(self._static_layout_cfg.side_offset_m),
            0.0,
            float(self._static_layout_cfg.side_offset_m),
        ]))
        if lateral < -1e-6:
            lane_tag = 'left'
            suggested_side = 'right'
        elif lateral > 1e-6:
            lane_tag = 'right'
            suggested_side = 'left'
        else:
            lane_tag = 'center'
            suggested_side = 'right' if (self._static_pass_count % 2 == 0) else 'left'
        return lateral, lane_tag, suggested_side

    def _rolling_track_progress_from_total_m(self, target_total_m):
        track_length = float(self._geo.total_length)
        if track_length <= 0.0:
            return 0.0
        absolute_m = (float(self._static_spawn_progress_m) + float(target_total_m)) % track_length
        return float(absolute_m / track_length)

    def _rolling_target_coords(self, target_total_m, lateral_offset_m=0.0):
        return self._coords_at_progress(
            self._rolling_track_progress_from_total_m(target_total_m),
            lateral_offset_m=float(lateral_offset_m),
            yaw_offset_deg=0.0,
        )

    def _update_static_layout_entry(
            self,
            car_idx,
            *,
            target,
            target_total_m=None,
            lateral_offset_m=None,
            lane_tag=None,
            suggested_evade_side=None,
            respawn_count=None):
        if self._static_layout is None:
            return
        if car_idx == self._learner_car_idx:
            learner = self._static_layout.get('learner')
            if learner is None:
                return
            learner['x'] = float(target['x'])
            learner['y'] = float(target['y'])
            learner['z'] = float(target['z'])
            learner['heading_rad'] = float(target['h'])
            learner['track_progress'] = float(target.get('progress', learner.get('track_progress', 0.0)))
            return
        for item in self._static_layout.get('obstacles', []):
            if int(item.get('car_idx', -1)) != int(car_idx):
                continue
            item['x'] = float(target['x'])
            item['y'] = float(target['y'])
            item['z'] = float(target['z'])
            item['heading_rad'] = float(target['h'])
            item['track_progress'] = float(target.get('progress', item.get('track_progress', 0.0)))
            if target_total_m is not None:
                item['target_total_progress_m'] = float(target_total_m)
                item['distance_ahead_m'] = float(target_total_m)
            if lateral_offset_m is not None:
                item['lateral_offset_m'] = float(lateral_offset_m)
            if lane_tag is not None:
                item['lane_tag'] = str(lane_tag)
            if suggested_evade_side is not None:
                item['suggested_evade_side'] = str(suggested_evade_side)
            if respawn_count is not None:
                item['respawn_count'] = int(respawn_count)
            break

    def _teleport_static_obstacle_to_target(self, car_idx, target, repeats=3):
        for _ in range(max(int(repeats), 1)):
            self._send_transform(
                car_idx,
                target['x'],
                target['y'],
                target['z'],
                0.0,
                0.0,
                math.degrees(target['h']),
                0.0,
            )
        self._manuals[car_idx].send(throttle=0.0, brake=1.0, steering=0.0)

    def _respawn_rolling_static_obstacle(self, car_idx, ego_total_m):
        if not self._rolling_static_task_enabled:
            return
        other_targets = [
            float(v) for k, v in self._static_obstacle_target_total_ms.items()
            if int(k) != int(car_idx)
        ]
        base_total_m = max([float(ego_total_m)] + other_targets) if other_targets else float(ego_total_m)
        target_total_m = float(base_total_m + np.random.uniform(
            float(self._static_layout_cfg.respawn_gap_m_min),
            float(self._static_layout_cfg.respawn_gap_m_max),
        ))
        lateral_offset_m, lane_tag, suggested_side = self._sample_rolling_lane_offset()
        target = self._rolling_target_coords(target_total_m, lateral_offset_m=lateral_offset_m)
        self._static_obstacle_target_total_ms[int(car_idx)] = float(target_total_m)
        self._static_obstacle_progress_m[int(car_idx)] = float(target['progress']) * self._geo.total_length
        self._static_obstacle_lateral_offsets[int(car_idx)] = float(lateral_offset_m)
        self._teleport_static_obstacle_to_target(int(car_idx), target)

        respawn_count = 0
        if self._static_layout is not None:
            for item in self._static_layout.get('obstacles', []):
                if int(item.get('car_idx', -1)) == int(car_idx):
                    respawn_count = int(item.get('respawn_count', 0)) + 1
                    break
        self._update_static_layout_entry(
            int(car_idx),
            target=target,
            target_total_m=target_total_m,
            lateral_offset_m=lateral_offset_m,
            lane_tag=lane_tag,
            suggested_evade_side=suggested_side,
            respawn_count=respawn_count,
        )

    def _sample_rolling_static_obstacle_targets(self):
        layout_seed = int(np.random.randint(1, 2**31 - 1))
        layout = sample_rolling_static_obstacle_layout(layout_seed, self._static_layout_cfg)
        self._static_layout_seed = layout_seed
        self._static_stabilize_remaining = int(self._static_stabilization_steps)
        self._static_pass_count = 0
        self._static_last_passed_obstacle_id = -1
        self._static_failed_obstacle_id = -1
        self._static_passed = {}
        self._static_passed_ids = []
        self._static_obstacle_progress_m = {}
        self._static_obstacle_target_total_ms = {}
        self._static_obstacle_lateral_offsets = {}

        targets = {}
        learner = layout['learner']
        self._static_spawn_progress_m = float(learner['track_progress']) * self._geo.total_length
        learner_target = self._coords_at_progress(
            float(learner['track_progress']),
            lateral_offset_m=float(learner.get('lateral_offset_m', learner.get('lateral_offset', 0.0))),
            yaw_offset_deg=0.0,
        )
        targets[0] = learner_target
        learner['x'] = float(learner_target['x'])
        learner['y'] = float(learner_target['y'])
        learner['z'] = float(learner_target['z'])
        learner['heading_rad'] = float(learner_target['h'])

        for item in layout.get('obstacles', []):
            car_idx = int(item['car_idx'])
            target_total_m = float(item.get('distance_ahead_m', 0.0))
            lateral_offset_m = float(item.get('lateral_offset_m', 0.0))
            obstacle_target = self._rolling_target_coords(
                target_total_m,
                lateral_offset_m=lateral_offset_m,
            )
            self._static_obstacle_target_total_ms[car_idx] = target_total_m
            self._static_obstacle_progress_m[car_idx] = float(obstacle_target['progress']) * self._geo.total_length
            self._static_obstacle_lateral_offsets[car_idx] = lateral_offset_m
            targets[car_idx] = obstacle_target
            item['x'] = float(obstacle_target['x'])
            item['y'] = float(obstacle_target['y'])
            item['z'] = float(obstacle_target['z'])
            item['heading_rad'] = float(obstacle_target['h'])
            item['track_progress'] = float(obstacle_target['progress'])
            item['target_total_progress_m'] = float(target_total_m)
        self._static_layout = layout
        return targets

    def _decorate_static_reset_info(self, car_idx, info):
        if not self._static_task_enabled:
            return info
        out = dict(info)
        out['static_task_mode'] = self._task_mode
        out['static_stabilizing'] = bool(car_idx == self._learner_car_idx and self._static_stabilize_remaining > 0)
        out['static_pass_count'] = int(self._static_pass_count)
        out['static_last_passed_obstacle_id'] = int(self._static_last_passed_obstacle_id)
        out['static_failed_obstacle_id'] = int(self._static_failed_obstacle_id)
        out['static_layout_seed'] = int(self._static_layout_seed or 0)
        if car_idx == self._learner_car_idx and self._static_layout is not None:
            out['static_layout'] = self._static_layout
        return out

    def _curvature_speed_control(self, cl_idx, speed_ms, heading_err_rad=0.0):
        """Variable-speed controller for steer-only curriculum.

        Uses track max_speed 횞 70%: straights ~124 km/h, tight corners ~48 km/h.
        Returns (throttle, brake) in [0, 1].
        """
        tgt_kmh = self._geo.get_target_speed_kmh(cl_idx)
        tgt = tgt_kmh / 3.6

        if speed_ms < tgt:
            return min(1.0, (tgt - speed_ms) * 0.5), 0.0
        else:
            return 0.0, min(1.0, (speed_ms - tgt) * 0.3)

    def _connect(self):
        if self._connected:
            return
        self._vinfo_open_all()
        self._collisions.open()
        self._fstep.connect()
        self._connected = True

    def _collect_car_collisions(self, timeout=0.02):
        """Return {entity_id: [collision_detail, ...]} for same-instance contacts."""
        try:
            events = self._collisions.recv(timeout=timeout)
        except Exception:
            return {}

        direct_pairs = {}
        for ev in events:
            entity_id = ev.get('entity_id', '')
            if entity_id not in self._entity_id_to_idx:
                continue
            for item in ev.get('items', []):
                other_id = item.get('collision_object_id', '')
                if other_id not in self._entity_id_to_idx or other_id == entity_id:
                    continue
                key = (entity_id, other_id)
                if key in direct_pairs:
                    continue
                loc = item.get('location') or {}
                vel = item.get('velocity') or {}
                direct_pairs[key] = {
                    'other_id': other_id,
                    'object_type': int(item.get('object_type', -1)),
                    'location': {
                        'x': float(loc.get('x', 0.0)),
                        'y': float(loc.get('y', 0.0)),
                        'z': float(loc.get('z', 0.0)),
                    },
                    'velocity': {
                        'x': float(vel.get('x', 0.0)),
                        'y': float(vel.get('y', 0.0)),
                        'z': float(vel.get('z', 0.0)),
                    },
                    'synthetic': False,
                }

        collision_map = {}
        all_pairs = dict(direct_pairs)
        for (entity_id, other_id), detail in list(direct_pairs.items()):
            reverse_key = (other_id, entity_id)
            if reverse_key in all_pairs:
                continue
            all_pairs[reverse_key] = {
                'other_id': entity_id,
                'object_type': detail['object_type'],
                'location': dict(detail['location']),
                'velocity': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                'synthetic': True,
            }

        for (entity_id, _), detail in sorted(all_pairs.items()):
            collision_map.setdefault(entity_id, []).append(detail)
        return collision_map

    def _refresh_camera_cache(self, timeout=0.0):
        """Update latest camera frame cache for all cars with cameras."""
        if self._camera_receiver is None or not self._camera_ports:
            return

        for c, port in enumerate(self._camera_ports):
            if c >= self.n_cars:
                break
            frame = None
            if timeout and self._camera_receiver.get_latest_frame(port) is None:
                frames = self._camera_receiver.wait_for_first_frames(
                    timeout=timeout, required_ports=[port])
                frame = frames.get(port)
            else:
                frame = self._camera_receiver.get_latest_frame(port)
            self._latest_camera_frames[c] = frame

    def get_latest_camera_frame(self, car_idx=0):
        if car_idx < 0 or car_idx >= self.n_cars:
            return None
        return self._latest_camera_frames[car_idx]

    def get_latest_camera_rgb(self, car_idx=0):
        frame = self.get_latest_camera_frame(car_idx)
        return None if frame is None else frame.image_rgb

    def _vinfo_open_all(self):
        for v in self._vinfos_list:
            v.open()

    def _vinfo_drain_all(self):
        for v in self._vinfos_list:
            v.drain()

    def _vinfo_recv_all(self, timeout=0.5):
        vehicles = []
        for v in self._vinfos_list:
            vehicles.extend(v.recv(timeout=timeout))
        return vehicles

    def _vinfo_close_all(self):
        for v in self._vinfos_list:
            v.close()

    @staticmethod
    def _body_frame_offset(ego_vinfo, world_x, world_y):
        dx = float(world_x - ego_vinfo['x'])
        dy = float(world_y - ego_vinfo['y'])
        yaw_rad = math.radians(float(ego_vinfo.get('rot_z', 0.0)))
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        return local_x, local_y

    def _classify_collision_side(self, ego_vinfo, other_vinfo=None, point=None):
        if other_vinfo is not None:
            local_x, local_y = self._body_frame_offset(
                ego_vinfo, other_vinfo['x'], other_vinfo['y'])
        elif point is not None:
            local_x, local_y = self._body_frame_offset(
                ego_vinfo, point.get('x', ego_vinfo['x']),
                point.get('y', ego_vinfo['y']))
        else:
            return 'unknown'

        if abs(local_x) >= abs(local_y):
            return 'front' if local_x >= 0.0 else 'rear'
        return 'left' if local_y >= 0.0 else 'right'

    @staticmethod
    def _collision_relative_speed_kmh(ego_vinfo, other_vinfo):
        if other_vinfo is None:
            return None
        dvx = float(ego_vinfo.get('vx', 0.0) - other_vinfo.get('vx', 0.0))
        dvy = float(ego_vinfo.get('vy', 0.0) - other_vinfo.get('vy', 0.0))
        dvz = float(ego_vinfo.get('vz', 0.0) - other_vinfo.get('vz', 0.0))
        return math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz) * 3.6

    def _build_collision_details(self, entity_id, ego_vinfo, collision_entries, vinfo_map):
        details = []
        for entry in collision_entries:
            other_id = entry.get('other_id', '')
            point = entry.get('location') or {}
            point_xyz = {
                'x': float(point.get('x', 0.0)),
                'y': float(point.get('y', 0.0)),
                'z': float(point.get('z', 0.0)),
            }
            other_vinfo = vinfo_map.get(other_id)
            details.append({
                'with': other_id,
                'object_type': int(entry.get('object_type', -1)),
                'side': self._classify_collision_side(
                    ego_vinfo, other_vinfo=other_vinfo, point=point_xyz),
                'rel_speed_kmh': self._collision_relative_speed_kmh(
                    ego_vinfo, other_vinfo),
                'point': point_xyz,
                'synthetic': bool(entry.get('synthetic', False)),
            })
        details.sort(key=lambda item: item['with'])
        return details

    @staticmethod
    def _collision_signature(collision_details):
        return '|'.join(
            f'{detail["with"]}:{detail["side"]}:{detail["point"]["x"]:.1f}:'
            f'{detail["point"]["y"]:.1f}'
            for detail in collision_details
        )

    @staticmethod
    def _format_collision_log(collision_details):
        parts = []
        for detail in collision_details:
            rel_speed = detail.get('rel_speed_kmh')
            rel_str = '?' if rel_speed is None else f'{rel_speed:.0f}'
            point = detail.get('point') or {}
            parts.append(
                f'{detail["with"]}/side={detail["side"]}/rel={rel_str}km/h/'
                f'type={detail["object_type"]}/'
                f'pt=({point.get("x", 0.0):.1f},{point.get("y", 0.0):.1f},{point.get("z", 0.0):.1f})'
            )
        return '; '.join(parts)

    def _register_recent_collision_targets(self, c, collision_details):
        if self._dirty_pass_window_steps <= 0:
            return
        now_step = int(self._shared_episode_length(c))
        cutoff = now_step - max(self._dirty_pass_window_steps, 0)
        recent = self._recent_collision_targets[c]
        for target_idx, last_step in list(recent.items()):
            if int(last_step) < cutoff:
                recent.pop(target_idx, None)
        for detail in collision_details:
            other_id = str(detail.get('with', '') or '')
            target_idx = self._entity_id_to_idx.get(other_id)
            if target_idx is None or int(target_idx) == int(c):
                continue
            rel_speed = detail.get('rel_speed_kmh')
            if (rel_speed is not None and
                    float(rel_speed) < self._dirty_pass_min_rel_speed_kmh):
                continue
            recent[int(target_idx)] = now_step

    def _apply_dirty_pass_filter(self, c, reward, reward_info):
        if self._dirty_pass_window_steps <= 0 or not reward_info:
            return reward
        now_step = int(self._shared_episode_length(c))
        cutoff = now_step - max(self._dirty_pass_window_steps, 0)
        recent = self._recent_collision_targets[c]
        for target_idx, last_step in list(recent.items()):
            if int(last_step) < cutoff:
                recent.pop(target_idx, None)
        overtake_targets = [int(t) for t in (reward_info.get('overtake_targets', []) or [])]
        if not overtake_targets:
            return reward
        dirty_targets = sorted({target for target in overtake_targets if target in recent})
        if not dirty_targets:
            return reward

        removed_ps = 0.0
        for item in (reward_info.get('r_ps_by_target', []) or []):
            target_idx = int(item.get('target', -9999))
            contrib = float(item.get('reward', 0.0))
            if target_idx in dirty_targets and contrib > 0.0:
                removed_ps += contrib
        if removed_ps <= 0.0:
            removed_ps = max(0.0, float(reward_info.get('r_ps', 0.0)))

        extra_penalty = self._dirty_pass_penalty * float(len(dirty_targets))
        total_penalty = removed_ps + extra_penalty
        if total_penalty <= 0.0:
            return reward

        reward -= total_penalty
        reward_info['r_ps'] = float(reward_info.get('r_ps', 0.0)) - removed_ps
        reward_info['r_dirty_pass'] = float(reward_info.get('r_dirty_pass', 0.0)) - total_penalty
        reward_info['dirty_pass_step'] = int(len(dirty_targets))
        reward_info['dirty_pass_targets'] = dirty_targets
        return reward

    def _get_vinfo_all(self):
        """Step to get fresh VehicleInfo for all cars."""
        if not self._connected:
            return {}
        for attempt in range(5):
            for m in self._manuals:
                m.send(throttle=0.0, brake=1.0, steering=0.0)
            try:
                self._fstep.step_and_save(1)
            except (ConnectionError, OSError, AttributeError):
                return {}
            time.sleep(0.05)
            vehicles = self._vinfo_recv_all(timeout=1.0)
            if vehicles:
                return {v['id']: v for v in vehicles}
            self._vinfo_drain_all()
        return {}

    def _rebuild_native_transport_bundle(self, hub=None):
        """Recreate the v1.78 shared hub plus by-id control senders."""
        self._native_hub = hub or NativeControlHub(
            host=self._sim_host,
            port=self._native_ctrl_port,
            timeout=10,
        )
        self._fstep = NativeFstepClient(
            host=self._sim_host,
            port=self._native_ctrl_port,
            hub=self._native_hub,
        )
        self._manuals = [
            NativeManualControlSender(
                host=self._sim_host,
                port=self._native_ctrl_port,
                entity_id=self._entity_ids[c],
                hub=self._native_hub,
            )
            for c in range(self.n_cars)
        ]
        self._transforms = [
            NativeTransformControlSender(
                host=self._sim_host,
                port=self._native_ctrl_port,
                entity_id=self._entity_ids[c],
                hub=self._native_hub,
            )
            for c in range(self.n_cars)
        ]

    def _native_hard_reset_via_shared_hub(self):
        """Reset the current v1.78 scenario via a fresh native session.

        Validated sequence:
        1. let the old training session exist while the instance is running
        2. close that old shared hub
        3. connect a fresh hub
        4. send STOP, wait
        5. send PLAY, wait
        6. reuse that same fresh hub for fstep/manual and verify VehicleInfo
        """
        if self._native_ctrl_port is None or self._native_hub is None:
            return {}

        def _pack_str(text):
            data = str(text or '').encode('utf-8')
            return struct.pack('<I', len(data)) + data

        def _parse_result(payload):
            if len(payload) < 8:
                return None
            result_code, detail_code = struct.unpack_from('<II', payload, 0)
            return {'result_code': result_code, 'detail_code': detail_code}

        print(f'[HardReset] inst={self.instance_id} shared-hub reset enter',
              flush=True)
        new_hub = None
        try:
            if self._connected:
                try:
                    self._fstep.close()
                except Exception:
                    pass
                self._connected = False
            if self._native_hub is not None:
                try:
                    self._native_hub.close()
                except Exception:
                    pass
            time.sleep(1.0)

            new_hub = NativeControlHub(
                host=self._sim_host,
                port=self._native_ctrl_port,
                timeout=10,
            )
            new_hub.connect()

            _, payload = new_hub.request(
                0x1505,
                struct.pack('<I', SCENARIO_STOP) + _pack_str(''),
            )
            print(f'[HardReset] inst={self.instance_id} stop -> {_parse_result(payload)}',
                  flush=True)
            time.sleep(5.0)

            _, payload = new_hub.request(
                0x1505,
                struct.pack('<I', SCENARIO_PLAY) + _pack_str(''),
            )
            play_resp = _parse_result(payload)
            print(f'[HardReset] inst={self.instance_id} play -> {play_resp}',
                  flush=True)
            if not play_resp or play_resp.get('result_code') != 0:
                return {}
            time.sleep(5.0)

            self._rebuild_native_transport_bundle(hub=new_hub)
            new_hub = None
            self._connected = False
            self._connect()
            self._vinfo_drain_all()
            self._collisions.drain()
            vinfo_map = self._get_vinfo_all()
            print(f'[HardReset] inst={self.instance_id} shared-hub vinfo_count={len(vinfo_map)}',
                  flush=True)
            return vinfo_map
        except Exception as e:
            print(f'[HardReset] inst={self.instance_id} shared-hub reset failed: {e}',
                  flush=True)
            return {}
        finally:
            if new_hub is not None:
                try:
                    new_hub.close()
                except Exception:
                    pass

    def _harness_reset(self):
        """Full harness reset on the currently loaded suite."""
        if self._native_ctrl_port is not None:
            vinfo_map = self._native_hard_reset_via_shared_hub()
            if vinfo_map:
                return vinfo_map
        print(f'[HardReset] inst={self.instance_id} enter connected={self._connected}',
              flush=True)
        if self._connected:
            print(f'[HardReset] inst={self.instance_id} closing fstep', flush=True)
            self._fstep.close()
            self._connected = False
        print(f'[HardReset] inst={self.instance_id} before reset_instance rpc',
              flush=True)
        harness_ok = self._harness.reset_instance(self.instance_id)
        print(f'[HardReset] inst={self.instance_id} reset_instance rpc -> {harness_ok}',
              flush=True)
        if harness_ok:
            time.sleep(0.5)
        if self._native_ctrl_port is not None:
            self._fstep = NativeFstepClient(
                host=self._sim_host,
                port=self._native_ctrl_port,
                hub=self._native_hub,
            )
        else:
            self._fstep = FstepClient(host=self._sim_host, port=self._fstep_port)
        try:
            print(f'[HardReset] inst={self.instance_id} reconnecting fstep',
                  flush=True)
            self._connect()
            print(f'[HardReset] inst={self.instance_id} reconnect ok', flush=True)
        except OSError:
            print(f'[HardReset] inst={self.instance_id} reconnect failed', flush=True)
            pass
        self._vinfo_drain_all()
        self._collisions.drain()
        vinfo_map = self._get_vinfo_all()
        print(f'[HardReset] inst={self.instance_id} vinfo_count={len(vinfo_map)}',
              flush=True)
        return vinfo_map

    def _wait_for_vinfo_map(self, timeout_s=5.0, poll_s=0.1):
        """Poll for fresh VehicleInfo after launch/reset until timeout."""
        deadline = time.time() + timeout_s
        latest = {}
        while time.time() < deadline:
            latest = self._get_vinfo_all()
            if latest:
                return latest
            time.sleep(poll_s)
        return latest

    def try_reconnect(self, node_agent_client=None):
        """Attempt to restore a dead instance.

        Three-level escalation:
          1. Reconnect sockets (fstep + vinfo + collision)
          2. Full harness/shared-hub hard reset (existing path)
          3. Ask node_agent to relaunch the sim process (requires client)

        Returns True on success (self._dead cleared), False to retry later.
        """
        if not self._dead or self._permanent_dead:
            return not self._dead

        self._reconnect_attempts += 1
        self._last_reconnect_wall = time.time()
        attempt = self._reconnect_attempts
        print(f'[Watchdog] Inst{self._instance_slot} reconnect attempt '
              f'{attempt}: socket re-open', flush=True)

        # Level 1: close + reopen sockets. Works if sim process is alive
        # and only the TCP connection dropped.
        try:
            try:
                self._fstep.close()
            except Exception:
                pass
            self._connected = False
            if self._native_ctrl_port is not None:
                self._fstep = NativeFstepClient(
                    host=self._sim_host,
                    port=self._native_ctrl_port,
                    hub=self._native_hub,
                )
            else:
                self._fstep = FstepClient(
                    host=self._sim_host, port=self._fstep_port)
            self._connect()
            # Probe: drain + one step attempt
            self._vinfo_drain_all()
            self._collisions.drain()
            self._fstep.step_and_save(1)
            vinfo_map = self._wait_for_vinfo_map(timeout_s=3.0, poll_s=0.1)
            if vinfo_map:
                print(f'[Watchdog] Inst{self._instance_slot} revived at '
                      f'level 1 (socket)', flush=True)
                self._dead = False
                self._consecutive_errors = 0
                self._reconnect_attempts = 0
                return True
        except (TimeoutError, ConnectionError, OSError) as e:
            print(f'[Watchdog] Inst{self._instance_slot} level 1 failed: {e}',
                  flush=True)

        # Level 2: full harness reset (existing hard-reset path).
        print(f'[Watchdog] Inst{self._instance_slot} trying level 2 '
              f'(harness hard-reset)', flush=True)
        try:
            vinfo_map = self._harness_reset()
            if vinfo_map:
                print(f'[Watchdog] Inst{self._instance_slot} revived at '
                      f'level 2 (harness)', flush=True)
                self._dead = False
                self._consecutive_errors = 0
                self._reconnect_attempts = 0
                return True
        except Exception as e:
            print(f'[Watchdog] Inst{self._instance_slot} level 2 failed: {e}',
                  flush=True)

        # Level 3: ask node_agent to relaunch the sim process.
        if node_agent_client is None:
            print(f'[Watchdog] Inst{self._instance_slot} level 3 skipped '
                  f'(no node_agent client)', flush=True)
        else:
            print(f'[Watchdog] Inst{self._instance_slot} trying level 3 '
                  f'(node_agent relaunch_instance id={self.instance_id})',
                  flush=True)
            try:
                node_agent_client.relaunch_instance(
                    inst_id=int(self.instance_id))
                # sim needs time to load + native_ready
                time.sleep(10.0)
                # Reconnect sockets to the new process
                try:
                    self._fstep.close()
                except Exception:
                    pass
                self._connected = False
                if self._native_ctrl_port is not None:
                    self._fstep = NativeFstepClient(
                        host=self._sim_host,
                        port=self._native_ctrl_port,
                        hub=self._native_hub,
                    )
                else:
                    self._fstep = FstepClient(
                        host=self._sim_host, port=self._fstep_port)
                self._connect()
                # Re-arm scenario via harness reset (loads suite, sets fstep, PLAY)
                vinfo_map = self._harness_reset()
                if vinfo_map:
                    print(f'[Watchdog] Inst{self._instance_slot} revived at '
                          f'level 3 (relaunch)', flush=True)
                    self._dead = False
                    self._consecutive_errors = 0
                    self._reconnect_attempts = 0
                    return True
            except Exception as e:
                print(f'[Watchdog] Inst{self._instance_slot} level 3 failed: '
                      f'{e}', flush=True)

        # All levels failed this round - escalate if attempts exceed budget.
        if self._reconnect_attempts >= 5:
            self._permanent_dead = True
            print(f'[Watchdog] Inst{self._instance_slot} PERMANENTLY DEAD '
                  f'after {self._reconnect_attempts} attempts',
                  flush=True)
        return False

    def reset_and_reconnect(self):
        """Rewire every transport socket to a freshly relaunched sim.

        Called by PeriodicResetManager *after* prepare_host_with_retry()
        has killed + relaunched + suite-loaded + PLAY'd the instance on
        the Windows host. Sim is already running and accepting
        connections - our job is only to re-open sockets on the learner
        side and reset per-episode Python state so the next env.step()
        starts clean.

        Unlike try_reconnect() (which tries to recover from an unknown
        fault), this is invoked on a known-healthy fresh sim. No retry
        escalation, no harness reset - just swap sockets and clear
        counters.
        """
        slot = self._instance_slot
        print(f'[PeriodicReset] Inst{slot} reset_and_reconnect: begin',
              flush=True)

        # ---- 1) Close stale transports (old sim is dead) ----
        if self._connected:
            try:
                self._fstep.close()
            except Exception:
                pass
        self._connected = False

        for m in getattr(self, '_manuals', []):
            try:
                m.close()
            except Exception:
                pass
        for t in getattr(self, '_transforms', []):
            try:
                t.close()
            except Exception:
                pass
        if self._native_hub is not None:
            try:
                self._native_hub.close()
            except Exception:
                pass
            self._native_hub = None
        try:
            self._collisions.close()
        except Exception:
            pass
        try:
            self._vinfo_close_all()
        except Exception:
            pass

        time.sleep(0.5)  # let OS release TIME_WAIT endpoints

        # ---- 2) Build fresh transport clients pointing at new sim ----
        if self._native_ctrl_port is not None:
            self._rebuild_native_transport_bundle()
        else:
            self._fstep = FstepClient(
                host=self._sim_host, port=self._fstep_port)
            self._manuals = [
                ManualControlSender(
                    port=self._fstep_port + 2 + c, host=self._sim_host)
                for c in range(self.n_cars)
            ]
            self._transforms = [
                TransformControlSender(
                    port=self._fstep_port + 2 + self.n_cars + c,
                    host=self._sim_host)
                for c in range(self.n_cars)
            ]

        self._vinfos_list = [
            VehicleInfoReceiver(port=p) for p in self._vinfo_ports
        ]
        self._vinfo = self._vinfos_list[0]
        self._collisions = CollisionEventReceiver(
            port=self._fstep_port + 1)

        # ---- 3) Open sockets + drain startup packets ----
        self._connect()
        self._vinfo_drain_all()
        self._collisions.drain()

        # ---- 4) Reset per-episode + watchdog counters ----
        self._reset_instance_episode_counters()
        for c in range(self.n_cars):
            self._inactive[c] = False
        self._consecutive_errors = 0
        self._reconnect_attempts = 0
        self._permanent_dead = False
        self._last_reconnect_wall = time.time()
        self._resetting = False
        self._reset_ready = False

        # ---- 5) Per-car full episode reset against fresh vinfo ----
        # Without this, _last_progresses / _last_cl_idxs / _prev_positions
        # / _rewards[c] internal state stay stale from before the reset and
        # the next env.step() computes garbage rewards (huge negative
        # swept-SDF wall penalty + nonsensical progress delta + possible
        # fake lap completion). Ask the freshly-PLAY'd sim for one frame
        # of vinfo, then reuse the normal episode-end reset path so every
        # tracker is rebuilt around the current car positions.
        try:
            self._fstep.step_and_save(1)
        except Exception as e:
            print(f'[PeriodicReset] Inst{slot} step_and_save warmup '
                  f'failed: {e}', flush=True)
        vinfo_map = self._wait_for_vinfo_map(timeout_s=5.0, poll_s=0.1)
        if vinfo_map:
            targets = self._sample_full_scene_reset_targets()
            respawned = None
            if targets is not None:
                respawned = self.teleport_cars_to_targets(
                    targets, settle_steps=2, max_attempts=2,
                    teleport_repeats=1, tolerance_m=5.0,
                    prewait_all_stop=True)
                if respawned is None and self._requires_explicit_scene_spawn():
                    raise RuntimeError(
                        f'periodic-reset explicit spawn teleport failed '
                        f'for inst={self.instance_id} n_cars={self.n_cars}'
                    )
            if respawned is None:
                for c in range(self.n_cars):
                    vinfo = vinfo_map.get(self._entity_ids[c])
                    if vinfo is not None:
                        self._reset_car(c, vinfo)
        else:
            print(f'[PeriodicReset] Inst{slot} no vinfo after reconnect '
                  f'- per-car state left stale (will recover on next '
                  f'episode end)', flush=True)

        print(f'[PeriodicReset] Inst{slot} reset_and_reconnect: ok',
              flush=True)

    def reset_all(self):
        """Reset entire instance. Returns list of (obs, info) per car."""
        try:
            self._connect()
        except OSError:
            pass
        self._vinfo_drain_all()
        self._collisions.drain()
        vinfo_map = self._get_vinfo_all()
        if not vinfo_map:
            # Fresh startup often needs extra settle time before the first
            # VehicleInfo burst arrives. Do not escalate straight into a hard
            # reset, because that path is intended for recovery after a real
            # runtime fault, not for cold-start warmup.
            vinfo_map = self._wait_for_vinfo_map(timeout_s=8.0, poll_s=0.1)
        if not vinfo_map:
            vinfo_map = self._harness_reset()
        if not vinfo_map:
            vinfo_map = self._wait_for_vinfo_map(timeout_s=5.0, poll_s=0.1)
        self._refresh_camera_cache(timeout=1.0)
        self._reset_instance_episode_counters()

        for c in range(self.n_cars):
            self._inactive[c] = False
        targets = self._sample_full_scene_reset_targets()
        if self._requires_explicit_scene_spawn() and targets is None:
            raise RuntimeError(
                f'sampler returned no full-scene targets for inst={self.instance_id} '
                f'n_cars={self.n_cars}'
            )
        if targets is not None:
            respawned = self.teleport_cars_to_targets(
                targets, settle_steps=2, max_attempts=2,
                teleport_repeats=1, tolerance_m=5.0,
                prewait_all_stop=True)
            if self._requires_explicit_scene_spawn() and respawned is None:
                raise RuntimeError(
                    f'full-scene teleport failed for inst={self.instance_id} '
                    f'n_cars={self.n_cars}'
                )
            if respawned is not None:
                for c in range(self.n_cars):
                    obs, info = respawned[c]
                    if self._static_task_enabled and self.n_cars == 7:
                        info = self._decorate_static_reset_info(c, info)
                    else:
                        info = dict(info)
                    info['reset_via'] = 'scenario_reset'
                    respawned[c] = (obs, info)
                return [respawned[c] for c in range(self.n_cars)]
        results = []
        for c in range(self.n_cars):
            vinfo = vinfo_map.get(self._entity_ids[c])
            obs, info = self._reset_car(c, vinfo)
            info = dict(info)
            info['reset_via'] = 'scenario_reset'
            results.append((obs, info))
        return results

    def reset_scenario(self):
        """Force a harness stop/start reset and return fresh per-car state."""
        vinfo_map = self._harness_reset()
        if not vinfo_map:
            vinfo_map = self._wait_for_vinfo_map(timeout_s=5.0, poll_s=0.1)
        self._refresh_camera_cache(timeout=1.0)
        self._reset_instance_episode_counters()
        for c in range(self.n_cars):
            self._inactive[c] = False
        targets = self._sample_full_scene_reset_targets()
        if self._requires_explicit_scene_spawn() and targets is None:
            raise RuntimeError(
                f'sampler returned no scenario-reset targets for inst={self.instance_id} '
                f'n_cars={self.n_cars}'
            )
        if targets is not None:
            respawned = self.teleport_cars_to_targets(
                targets, settle_steps=2, max_attempts=2,
                teleport_repeats=1, tolerance_m=5.0,
                prewait_all_stop=True)
            if self._requires_explicit_scene_spawn() and respawned is None:
                raise RuntimeError(
                    f'scenario-reset teleport failed for inst={self.instance_id} '
                    f'n_cars={self.n_cars}'
                )
            if respawned is not None:
                if self._static_task_enabled and self.n_cars == 7:
                    for c in range(self.n_cars):
                        obs, info = respawned[c]
                        respawned[c] = (obs, self._decorate_static_reset_info(c, info))
                return [respawned[c] for c in range(self.n_cars)]
        results = []
        for c in range(self.n_cars):
            vinfo = vinfo_map.get(self._entity_ids[c])
            obs, info = self._reset_car(c, vinfo)
            results.append((obs, info))
        return results

    def hard_reset_instance(self):
        """Direct instance stop/start reset using node_agent reset_instance()."""
        print(f'[HardReset] inst={self.instance_id} hard_reset_instance enter',
              flush=True)
        vinfo_map = self._harness_reset()
        if not vinfo_map:
            print(f'[HardReset] inst={self.instance_id} waiting for vinfo map',
                  flush=True)
            vinfo_map = self._wait_for_vinfo_map(timeout_s=5.0, poll_s=0.1)
        print(f'[HardReset] inst={self.instance_id} post-wait vinfo_count={len(vinfo_map)}',
              flush=True)
        self._refresh_camera_cache(timeout=1.0)
        self._reset_instance_episode_counters()
        for c in range(self.n_cars):
            self._inactive[c] = False
        targets = self._sample_full_scene_reset_targets()
        if self._requires_explicit_scene_spawn() and targets is None:
            raise RuntimeError(
                f'sampler returned no hard-reset targets for inst={self.instance_id} '
                f'n_cars={self.n_cars}'
            )
        if targets is not None:
            respawned = self.teleport_cars_to_targets(
                targets, settle_steps=2, max_attempts=2,
                teleport_repeats=1, tolerance_m=5.0,
                prewait_all_stop=True)
            if self._requires_explicit_scene_spawn() and respawned is None:
                raise RuntimeError(
                    f'hard-reset teleport failed for inst={self.instance_id} '
                    f'n_cars={self.n_cars}'
                )
            if respawned is not None:
                for c in range(self.n_cars):
                    obs, info = respawned[c]
                    if self._static_task_enabled and self.n_cars == 7:
                        info = self._decorate_static_reset_info(c, info)
                    else:
                        info = dict(info)
                    info['reset_via'] = 'scenario_reset'
                    respawned[c] = (obs, info)
                return [respawned[c] for c in range(self.n_cars)]
        results = []
        for c in range(self.n_cars):
            vinfo = vinfo_map.get(self._entity_ids[c])
            obs, info = self._reset_car(c, vinfo)
            info = dict(info)
            info['reset_via'] = 'scenario_reset'
            results.append((obs, info))
        return results

    def reset_car(self, car_idx):
        """Reset one car at current position (no harness reset)."""
        vinfo = self._last_vinfos[car_idx]
        self._inactive[car_idx] = False
        return self._reset_car(car_idx, vinfo)

    def _sample_grid_start_targets_4car(self, car_indices):
        """4-car grid-start spawn - ego always at the rear.

        Ego (Car_1) is pinned to the anchor; NPC fleet (Car_2/3/4) is placed
        ahead at +20/+40/+60 m along the trackline. Using positive-only
        offsets sidesteps a coords-at-progress / progress-sequential round
        trip artifact where negative offsets can land at a higher reported
        progress than the anchor (track curvature / search bias near the
        start-finish wrap). Lateral nudge keeps the four cars from stacking
        on the racing line.

        Anchor progress is sampled via _random_spawn_coords so the existing
        spawn_pool_indices / spawn_pool_jitter behaviour is preserved.
        """
        track_len = max(float(self._geo.total_length), 1.0)
        # car_idx -> ahead offset (m). idx 0 (ego) at anchor, NPCs ahead.
        offsets_m = {0: 0.0, 1: 20.0, 2: 40.0, 3: 60.0}
        # Lateral nudge so cars don't stack on the racing line.
        lat_nudges = {0: -0.45, 1: -0.15, 2: 0.15, 3: 0.45}
        anchor_dict = self._random_spawn_coords()
        anchor_progress = float(anchor_dict.get('progress', 0.2))
        targets = {}
        for ci in car_indices:
            dprog = offsets_m.get(int(ci), 0.0) / track_len
            prog = (anchor_progress + dprog) % 1.0
            tgt = self._coords_at_progress(
                prog, lateral_offset_m=lat_nudges.get(int(ci), 0.0))
            targets[ci] = tgt
        return targets

    def _sample_realcar_ego_anchor_targets(self, car_indices):
        """Realcar 1vN spawn: put NPCs ahead of the learner, not opposite lap."""
        car_indices = sorted({int(c) for c in car_indices})
        ego = int(self._learner_car_idx)
        if ego < 0 or ego >= self.n_cars:
            ego = 0

        if self._spawn_sampler == 'manual_points':
            manual = self._sample_realcar_manual_spawn_targets(car_indices, ego)
            if manual:
                return manual
        if (self._spawn_sampler == 'uniform_plus_manual_points'
                and np.random.rand() < self._manual_spawn_extra_prob):
            manual = self._sample_realcar_manual_spawn_targets(car_indices, ego)
            if manual:
                return manual

        targets = {}
        if ego in car_indices:
            ego_target = self._uniform_plus_manual_spawn_coords() if (
                self._spawn_sampler == 'uniform_plus_manual_points'
            ) else self._random_spawn_coords()
            anchor_progress = float(ego_target.get('progress', 0.0)) % 1.0
            targets[ego] = self._coords_at_progress(anchor_progress)
        else:
            ego_vinfo = self._last_vinfos[ego] if ego < len(self._last_vinfos) else None
            if ego_vinfo:
                anchor_progress, _ = self._geo.get_track_progress_sequential(
                    ego_vinfo['x'], ego_vinfo['y'], self._last_cl_idxs[ego])
                anchor_progress = float(anchor_progress) % 1.0
            else:
                anchor_source = self._uniform_plus_manual_spawn_coords() if (
                    self._spawn_sampler == 'uniform_plus_manual_points'
                ) else self._random_spawn_coords()
                anchor_progress = float(anchor_source.get('progress', 0.0)) % 1.0

        track_len = max(float(self._geo.total_length), 1.0)
        ahead_min = max(0.0, float(self._npc_initial_ahead_min_m))
        ahead_max = max(ahead_min, float(self._npc_initial_ahead_max_m))
        lateral_options = (-0.45, 0.45)
        npc_order = 0
        for car_idx in car_indices:
            if car_idx == ego:
                continue
            ahead_m = float(np.random.uniform(ahead_min, ahead_max))
            if self.n_cars > 2:
                ahead_m += 18.0 * npc_order
            progress = (anchor_progress + ahead_m / track_len) % 1.0
            lateral = lateral_options[npc_order % len(lateral_options)]
            targets[car_idx] = self._coords_at_progress(
                progress,
                lateral_offset_m=lateral,
            )
            npc_order += 1

        return targets

    def _sample_realcar_manual_spawn_targets(self, car_indices, ego):
        points = list(_load_sangam_manual_spawn20())
        if not points:
            return None

        def _zone_rank(point):
            return int(point.get('id', 0)) % 10

        def _candidate_points(ego_point):
            zone = str(ego_point.get('zone', '') or '')
            same_zone = [
                p for p in points
                if str(p.get('zone', '') or '') == zone
                and int(p.get('id', -1)) != int(ego_point.get('id', -1))
            ]
            by_rank = {_zone_rank(p): p for p in same_zone}
            rank = _zone_rank(ego_point)
            offsets = []
            if zone == 'pitin':
                offsets.extend(range(-1, -rank - 1, -1))
                offsets.extend(range(1, 10 - rank))
            else:
                for delta in range(1, 10):
                    offsets.append(-delta)
                    offsets.append(delta)
            out = []
            used = set()
            for off in offsets:
                cand = by_rank.get(rank + off)
                if cand is None:
                    continue
                cid = int(cand.get('id', -1))
                if cid in used:
                    continue
                used.add(cid)
                out.append(cand)
            if len(out) < len(same_zone):
                for cand in same_zone:
                    cid = int(cand.get('id', -1))
                    if cid not in used:
                        used.add(cid)
                        out.append(cand)
            return out

        targets = {}
        if ego in car_indices:
            ego_point = points[int(np.random.randint(len(points)))]
            targets[ego] = self._manual_spawn_point_coords(ego_point)
        else:
            ego_vinfo = self._last_vinfos[ego] if ego < len(self._last_vinfos) else None
            ego_point = None
            if ego_vinfo:
                ego_point = self._nearest_manual_spawn_point(
                    float(ego_vinfo['x']), float(ego_vinfo['y']))
            if ego_point is None:
                ego_point = points[int(np.random.randint(len(points)))]

        candidates = _candidate_points(ego_point)
        npc_points = iter(candidates)
        for car_idx in car_indices:
            if car_idx == ego:
                continue
            try:
                point = next(npc_points)
            except StopIteration:
                return None
            targets[car_idx] = self._manual_spawn_point_coords(point)
        return targets

    def _sample_respawn_targets(self, car_indices, min_separation_m=30.0):
        """Pick respawn targets. For 2-car: spawn opposite to the other car (or random if both dead)."""
        targets = {}
        requested_all_cars = set(car_indices) == set(range(self.n_cars))
        if self._use_uniform_plus_manual_spawn_points() and requested_all_cars:
            return self._uniform_plus_manual_scene_targets(car_indices)
        if self._use_manual_spawn_points() and requested_all_cars:
            return self._manual_spawn_scene_targets(car_indices)
        # 1vN real-car mode: 4-car grid-start around a single anchor.
        if (self._multighost_realcar_mode and self.n_cars == 4
                and set(car_indices) == set(range(self.n_cars))):
            return self._sample_grid_start_targets_4car(car_indices)
        if (self._multighost_realcar_mode and self.n_cars >= 2
                and self._learner_car_idx >= 0):
            return self._sample_realcar_ego_anchor_targets(car_indices)
        import os
        if os.environ.get('DBG_RESPAWN'):
            print(f'[respawn_dbg] inst={self._instance_slot} n_cars={self.n_cars} '
                  f'car_indices={list(car_indices)} requested_all={requested_all_cars} '
                  f'cluster_fn={self._cluster_spawn_fn is not None} '
                  f'static_task={self._static_task_enabled} '
                  f'viewer={self._use_viewer_random_scene_spawn()} '
                  f'mc_mode={self._multicar_mode}', flush=True)
        if requested_all_cars and self._cluster_spawn_fn is not None:
            r = self._cluster_spawn_fn(self._geo)
            if os.environ.get('DBG_RESPAWN'):
                print(f'[respawn_dbg] cluster_spawn_fn returned keys={list(r.keys())}', flush=True)
            # Trim to actual instance car count: cluster_spawn_fn is sized for
            # the obs-mode (7-car) layout, but per-instance car count may be
            # smaller (e.g., 2-car suite with 666-dim obs).
            if len(r) > self.n_cars:
                r = {c: r[c] for c in range(self.n_cars) if c in r}
            return r
        if self._static_task_enabled and requested_all_cars:
            return self._sample_static_task_targets()
        if self._use_viewer_random_scene_spawn() and requested_all_cars:
            return self._sample_viewer_random_scene_targets()
        if (self._multicar_mode in (
                'mc7_phase1_639',
                'mc7_direct_645',
                'mc7_direct_657',
                'mc7_direct_675',
            )
                and self.n_cars == 7
                and self._mc7_spawn_template == 'opponents_uniform'
                and requested_all_cars):
            return self._sample_phase1_mc7_cluster_targets()
        if (self._multicar_mode == 'mc7_phase1_639'
                and self.n_cars == 7
                and self._mc7_spawn_template not in ('opponents', 'opponents_uniform')):
            return self._sample_phase1_mc7_cluster_targets()
        if (self._multicar_mode == 'mc7_phase1_639'
                and self.n_cars == 7
                and self._mc7_spawn_template in ('opponents', 'opponents_uniform')):
            for car_idx in car_indices:
                target = None
                for _ in range(32):
                    candidate = self._random_spawn_coords()
                    if all(
                        math.hypot(candidate['x'] - other['x'],
                                   candidate['y'] - other['y']) >= min_separation_m
                        for other in targets.values()
                    ):
                        target = candidate
                        break
                targets[car_idx] = target or self._random_spawn_coords()
            return targets
        if self._multicar_mode == 'mc4_phase1_609' and self.n_cars == 4:
            alive_progresses = []
            for j in range(self.n_cars):
                if j in car_indices or self._inactive[j]:
                    continue
                alive_progresses.append(float(self._last_progresses[j]))
            selected_progresses = []
            thresholds = [0.10, 0.08]
            for car_idx in car_indices:
                target = None
                target_progress = None
                for min_gap_lap in thresholds:
                    for _ in range(96):
                        lo, hi = self.SPAWN_RANGES[np.random.randint(len(self.SPAWN_RANGES))]
                        progress = float(np.random.uniform(lo, hi) % 1.0)
                        occupied = alive_progresses + selected_progresses
                        if occupied:
                            min_gap = min(
                                min(abs(progress - other), 1.0 - abs(progress - other))
                                for other in occupied
                            )
                            if min_gap < min_gap_lap:
                                continue
                        lat = 0.0 if np.random.rand() < 0.7 else float(np.random.uniform(-0.3, 0.3))
                        yaw_deg = float(np.random.uniform(-2.0, 2.0))
                        target = self._coords_at_progress(
                            progress, lateral_offset_m=lat, yaw_offset_deg=yaw_deg)
                        target_progress = progress
                        break
                    if target is not None:
                        break
                if target is None:
                    progress = float(np.random.uniform(0.0, 1.0))
                    target = self._coords_at_progress(progress)
                    target_progress = progress
                targets[car_idx] = target
                selected_progresses.append(target_progress)
            return targets
        if self.n_cars == 2:
            # If both cars are being reset, use random spawn
            if len(car_indices) == 2:
                for car_idx in car_indices:
                    targets[car_idx] = self._random_spawn_coords()
                # Ensure second car is opposite to first
                if 0 in targets and 1 in targets:
                    prog0, _ = self._geo.get_track_progress_sequential(
                        targets[0]['x'], targets[0]['y'], 0)
                    opp_prog = (prog0 + 0.5) % 1.0
                    n = self._geo.num_centerline_points
                    idx = int(opp_prog * n) % n
                    pt = self._geo._centerline[idx]
                    next_pt = self._geo._centerline[(idx + 1) % n]
                    h = math.atan2(float(next_pt[1] - pt[1]), float(next_pt[0] - pt[0]))
                    cl_z = float(self._geo._centerline_3d[idx, 2]) if self._geo._centerline_3d is not None else 3.0
                    targets[1] = {'x': float(pt[0]), 'y': float(pt[1]), 'z': cl_z + 0.5, 'h': h}
                return targets

            # Single car dead: spawn opposite to the other car
            for car_idx in car_indices:
                other_idx = 1 - car_idx
                other_vinfo = self._last_vinfos[other_idx]
                if other_vinfo:
                    other_prog, _ = self._geo.get_track_progress_sequential(
                        other_vinfo['x'], other_vinfo['y'],
                        self._last_cl_idxs[other_idx])
                    opp_prog = (other_prog + 0.5) % 1.0
                    n = self._geo.num_centerline_points
                    idx = int(opp_prog * n) % n
                    pt = self._geo._centerline[idx]
                    next_pt = self._geo._centerline[(idx + 1) % n]
                    dx = float(next_pt[0] - pt[0])
                    dy = float(next_pt[1] - pt[1])
                    h = math.atan2(dy, dx)
                    cl_z = float(self._geo._centerline_3d[idx, 2]) if self._geo._centerline_3d is not None else 3.0
                    targets[car_idx] = {'x': float(pt[0]), 'y': float(pt[1]),
                                        'z': cl_z + 0.5, 'h': h}
                else:
                    targets[car_idx] = self._random_spawn_coords()
        else:
            for car_idx in car_indices:
                target = None
                for _ in range(32):
                    candidate = self._random_spawn_coords()
                    if all(
                        math.hypot(candidate['x'] - other['x'],
                                   candidate['y'] - other['y']) >= min_separation_m
                        for other in targets.values()
                    ):
                        target = candidate
                        break
                targets[car_idx] = target or self._random_spawn_coords()
        return targets

    def _sample_phase1_mc7_cluster_targets(self):
        """Deterministic 64-anchor spawn for 7-car phase1 variants."""
        anchor_slot = 0
        if self.n_cars > 0:
            anchor_slot = self._instance_slot % 64
        template = self._get_mc7_spawn64()
        if self._mc7_spawn_template == 'opponents_uniform':
            return self._sample_phase1_mc7_uniform_targets(anchor_slot)
        anchor_progress = self._sample_mc7_anchor_progress(anchor_slot)
        pattern = template.get('cluster_pattern', [])
        targets = {}
        for c, item in enumerate(pattern):
            progress = (anchor_progress + float(item.get('progress_delta', 0.0))) % 1.0
            targets[c] = self._coords_at_progress(
                progress,
                lateral_offset_m=float(item.get('lateral_offset_m', 0.0)),
                yaw_offset_deg=0.0,
            )
        return targets

    def _sample_phase1_mc7_uniform_targets(self, anchor_slot):
        """Deterministic ego-anchor + stride-distributed opponent spawn."""
        template = self._get_mc7_spawn64()
        anchors = template.get('anchors', [])
        if not anchors:
            return {c: self._random_spawn_coords() for c in range(self.n_cars)}
        stride = int(template.get('anchor_stride', 9))
        targets = {}
        for c in range(self.n_cars):
            slot = (int(anchor_slot) + stride * c) % len(anchors)
            progress = float(anchors[slot].get('anchor_progress', 0.2)) % 1.0
            targets[c] = self._coords_at_progress(
                progress,
                lateral_offset_m=0.0,
                yaw_offset_deg=0.0,
            )
        return targets

    def _use_viewer_random_scene_spawn(self):
        return (
            self._spawn_sampler == 'viewer_random'
            and self.n_cars in (1, 2, 3, 4, 7)
        )

    def _use_manual_spawn_points(self):
        return (
            self._spawn_sampler == 'manual_points'
            and self.n_cars in (1, 2)
        )

    def _use_uniform_plus_manual_spawn_points(self):
        return (
            self._spawn_sampler in (
                'uniform_plus_manual_points',
                'uniform_plus_manual_points_plus_recovery',
            )
            and self.n_cars in (1, 2)
        )

    def _requires_explicit_scene_spawn(self):
        return (
            self._use_viewer_random_scene_spawn()
            or self._use_manual_spawn_points()
            or self._use_uniform_plus_manual_spawn_points()
        )

    def _sample_viewer_random_scene_targets(self):
        if not self._use_viewer_random_scene_spawn():
            return None
        lane_targets = None
        if callable(self._viewer_lane_targets_fn):
            lane_targets = self._viewer_lane_targets_fn()
        return sample_viewer_scene_targets(
            self.n_cars,
            rng=self._viewer_spawn_rng,
            z_lift=self._viewer_spawn_z_lift,
            lane_targets=lane_targets,
        )

    def _sample_full_scene_reset_targets(self):
        if self._static_task_enabled and self.n_cars == 7:
            return self._sample_static_task_targets()
        if self._use_uniform_plus_manual_spawn_points():
            return self._uniform_plus_manual_scene_targets(range(self.n_cars))
        if self._use_manual_spawn_points():
            return self._manual_spawn_scene_targets(range(self.n_cars))
        if (self._multighost_realcar_mode and self.n_cars >= 2
                and self._learner_car_idx >= 0):
            return self._sample_realcar_ego_anchor_targets(range(self.n_cars))
        viewer_targets = self._sample_viewer_random_scene_targets()
        if self._use_viewer_random_scene_spawn():
            return viewer_targets
        if viewer_targets is not None:
            return viewer_targets
        if (self._multicar_mode in (
                'mc7_phase1_639',
                'mc7_direct_645',
                'mc7_direct_657',
                'mc7_direct_675',
            )
                and self.n_cars == 7):
            return self._sample_phase1_mc7_cluster_targets()
        if self._multicar_mode == 'mc4_phase1_609' and self.n_cars == 4:
            return self._sample_phase1_initial_spawn_targets()
        return None

    def _sample_mc7_anchor_progress(self, anchor_slot):
        """Return a deterministic anchor progress for the active mc7 template."""
        anchors = self._get_mc7_spawn64().get('anchors', [])
        if not anchors:
            return 0.2
        slot = int(anchor_slot) % len(anchors)
        return float(anchors[slot].get('anchor_progress', 0.2))

    def _get_mc7_spawn64(self):
        if self._mc7_spawn_template == 'opponents_uniform':
            return _load_mc7_opponents_uniform_spawn64()
        if self._mc7_spawn_template == 'opponents':
            return _load_mc7_opponents_spawn64()
        return _load_mc7_phase1_spawn64()

    def _sync_after_external_step(self, vinfo_map, skipped=None):
        """Refresh baseline state after an out-of-band shared fixed-step."""
        skipped = set(skipped or [])
        for c in range(self.n_cars):
            if c in skipped:
                continue
            vinfo = vinfo_map.get(self._entity_ids[c])
            if vinfo is None:
                continue
            self._last_vinfos[c] = vinfo
            self._prev_positions[c] = (vinfo['x'], vinfo['y'])
            self._pos_stuck_anchors[c] = (vinfo['x'], vinfo['y'])
            self._pos_stuck_timers[c] = 0
            progress, idx = self._geo.get_track_progress_sequential(
                vinfo['x'], vinfo['y'], self._last_cl_idxs[c])
            self._last_progresses[c] = progress
            self._last_cl_idxs[c] = idx

    @staticmethod
    def _vinfo_speed_ms(vinfo):
        return math.sqrt(
            float(vinfo.get('vx', 0.0) or 0.0) ** 2 +
            float(vinfo.get('vy', 0.0) or 0.0) ** 2 +
            float(vinfo.get('vz', 0.0) or 0.0) ** 2)

    @staticmethod
    def _replace_vinfo_velocity(vinfo, vx, vy, vz=0.0):
        out = dict(vinfo)
        out['vx'] = float(vx)
        out['vy'] = float(vy)
        out['vz'] = float(vz)
        out['accel_x'] = 0.0
        out['accel_y'] = 0.0
        out['accel_z'] = 0.0
        out['ang_vx'] = 0.0
        out['ang_vy'] = 0.0
        out['ang_vz'] = 0.0
        return out

    def _sanitize_vinfo_velocity(self, c, vinfo):
        """Use position-delta velocity when VehicleInfo reports impossible speed."""
        reported = self._vinfo_speed_ms(vinfo)
        if reported < 15.0 or c >= len(self._prev_positions):
            return vinfo

        px, py = self._prev_positions[c]
        x = float(vinfo.get('x', 0.0) or 0.0)
        y = float(vinfo.get('y', 0.0) or 0.0)
        dt = max(float(getattr(self, '_last_fstep_count', 1)) /
                 max(float(self._sim_fps), 1.0), 1e-3)
        dx = x - float(px)
        dy = y - float(py)
        delta_speed = math.hypot(dx, dy) / dt
        if delta_speed > max(5.0, reported * 0.5):
            return vinfo

        yaw = math.radians(float(vinfo.get('rot_z', 0.0) or 0.0))
        wx = dx / dt
        wy = dy / dt
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        vx = cos_y * wx + sin_y * wy
        vy = -sin_y * wx + cos_y * wy
        return self._replace_vinfo_velocity(vinfo, vx, vy, 0.0)

    def _sanitize_reset_vinfo_velocity(self, vinfo):
        if self._vinfo_speed_ms(vinfo) < 15.0:
            return vinfo
        return self._replace_vinfo_velocity(vinfo, 0.0, 0.0, 0.0)

    def _build_base_obs(self, c, vinfo, progress, step_count, max_steps,
                        prev_steer, prev_accel, *,
                        is_off_course=False, is_wall_contact=False):
        builder = (
            self._features[c].build_lookahead5
            if self._use_lookahead5_obs else self._features[c].build
        )
        return builder(
            vinfo, progress, step_count, max_steps,
            prev_steer, prev_accel,
            is_off_course=is_off_course,
            is_wall_contact=is_wall_contact,
        )

    def _snapshot_car(self, c):
        """Build current observation/info without advancing simulation."""
        if self._inactive[c]:
            return self._default_obs(), self._inactive_info(c)
        vinfo = self._last_vinfos[c]
        if vinfo is None:
            return self._default_obs(), self._default_info()

        progress = self._last_progresses[c]
        off_course = self._geo.is_off_course(vinfo['x'], vinfo['y'])
        try:
            dl, dr = self._geo.get_wall_distances(vinfo['x'], vinfo['y'])
            wall_contact = min(dl, dr) < self._rewards[c].WALL_CONTACT_DIST
        except Exception:
            wall_contact = False

        if self._multicar:
            opponent_vinfos = []
            opp_s_ms = []
            for j in range(self.n_cars):
                if j == c or self._inactive[j]:
                    continue
                other = self._last_vinfos[j]
                if other is None:
                    continue
                opponent_vinfos.append(other)
                opp_s_ms.append(self._last_progresses[j] * self._geo.total_length)
            obs = self._build_multicar_obs(
                c, vinfo, progress, off_course, wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=progress * self._geo.total_length,
                car_contact=False,
            )
        else:
            obs = self._build_base_obs(
                c,
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact)
        # Ghost: append ghost obs (mirrors step/reset_car paths)
        if (self._ghost is not None and
                (self._learner_car_idx < 0 or c == self._learner_car_idx)):
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
            ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
            ph_obs = self._ghost.get_obs(
                float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                float(progress), ego_lat, ego_v_fwd)
            obs = np.concatenate([obs, np.array(ph_obs, dtype=np.float32)])
        # Multi-ghost: append 126-dim sorted obs (no mask on this path - soft-reset
        # mid-episode; mask only fires during regular step obs to avoid corrupting
        # the boundary observation).
        if self._multighost_realcar_mode:
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            mg_obs = self._build_realcar_ghost_obs_for_car(
                c, vinfo, progress, ego_yaw_rad)
            mg_obs = self._select_multighost_obs_for_policy(mg_obs)
            obs = np.concatenate([obs, mg_obs.astype(np.float32)])
        elif (self._multighost is not None and
                (self._learner_car_idx < 0 or c == self._learner_car_idx)):
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
            ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
            ego_v_lat = float(vinfo.get('vy', 0.0) or 0.0)
            tdx, tdy = self._geo.get_track_direction(
                float(vinfo['x']), float(vinfo['y']))
            ego_tangent = math.atan2(tdy, tdx)
            mg_obs = self._multighost.get_obs(
                float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                float(progress), ego_lat, ego_v_fwd, ego_v_lat,
                ego_track_tangent_rad=ego_tangent)
            mg_obs = self._select_multighost_obs_for_policy(mg_obs)
            obs = np.concatenate([obs, mg_obs.astype(np.float32)])
        obs = self._append_slip_estimator_obs(c, obs, vinfo)
        self._maybe_log_slip_dataset(c, vinfo)
        info = self._make_info(c, vinfo, progress)
        return obs, info

    def _build_realcar_ghost_obs_for_car(self, c, vinfo, progress, ego_yaw_rad):
        """Build 14-slot 126-dim ghost-layout obs for car `c` from real
        opponent vehicle positions in the same instance.

        Used in 1vN multi-car training (`_multighost_realcar_mode`) where the
        14 slots the state critic was trained on are filled from real cars
        instead of the multi_ghost lap-recording simulator. Each car gets its
        own ego-relative obs.
        """
        ego_lat = self._geo.get_signed_lateral_offset(
            float(vinfo['x']), float(vinfo['y']))
        ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
        ego_v_lat = float(vinfo.get('vy', 0.0) or 0.0)
        tdx, tdy = self._geo.get_track_direction(
            float(vinfo['x']), float(vinfo['y']))
        ego_tangent = math.atan2(tdy, tdx)

        radius_m = max(
            abs(ego_v_fwd) * float(self._ghost_radius_factor_s),
            float(self._ghost_radius_floor_m),
        )

        others = []
        for oc in range(self.n_cars):
            if oc == c:
                continue
            ovi = self._last_vinfos[oc] if oc < len(self._last_vinfos) else None
            if ovi is None:
                continue
            ox = float(ovi.get('x', 0.0))
            oy = float(ovi.get('y', 0.0))
            oyaw = math.radians(float(ovi.get('rot_z', 0.0)))
            oprog = (float(self._last_progresses[oc])
                     if oc < len(self._last_progresses) else 0.0)
            olat = self._geo.get_signed_lateral_offset(ox, oy)
            ovx = float(ovi.get('vx', 0.0) or 0.0)
            ovy = float(ovi.get('vy', 0.0) or 0.0)
            ovel = math.hypot(ovx, ovy)
            others.append({
                'x': ox, 'y': oy, 'yaw_rad': oyaw,
                'progress': oprog, 'lateral_offset': olat,
                'velocity_mps': ovel,
            })

        # Mix in alive virtual ghosts (multi_ghost) so every controlled car's
        # 14-slot grid sees real cars + virtual ghosts from its own frame.
        # The learner still owns ghost recording/reward; this is observation
        # sharing for frozen real-car opponents.
        if self._multighost is not None:
            track_len = float(self._geo.total_length)
            for slot in self._multighost.slots:
                if not slot.active or slot.ghost_x is None:
                    continue
                gx = float(slot.ghost_x)
                gy = float(slot.ghost_y)
                gyaw = float(slot.ghost_yaw or 0.0)
                gprog = (float(slot.ghost_progress)
                         if getattr(slot, 'ghost_progress', None) is not None
                         else 0.0)
                glat = self._geo.get_signed_lateral_offset(gx, gy)
                gvel = float(slot.ghost_velocity_mps or 0.0)
                others.append({
                    'x': gx, 'y': gy, 'yaw_rad': gyaw,
                    'progress': gprog, 'lateral_offset': glat,
                    'velocity_mps': gvel,
                })

        out = build_realcar_ghost_obs(
            ego_x=float(vinfo['x']), ego_y=float(vinfo['y']),
            ego_yaw_rad=float(ego_yaw_rad),
            ego_progress=float(progress),
            ego_lateral_offset=ego_lat,
            ego_v_fwd_mps=ego_v_fwd, ego_v_lat_mps=ego_v_lat,
            ego_track_tangent_rad=ego_tangent,
            other_cars=others,
            radius_m=radius_m,
            track_length_m=float(self._geo.total_length),
        )
        # NPC handicap: zero out the 7 behind slots so frozen opponents only
        # react to cars/ghosts ahead of them. Ego keeps the full layout.
        if self._learner_car_idx >= 0 and c != self._learner_car_idx:
            from morai_rl.features import (
                MULTIGHOST_DIMS_PER_SLOT, MULTIGHOST_N_SLOTS_AHEAD,
            )
            behind_start = MULTIGHOST_N_SLOTS_AHEAD * MULTIGHOST_DIMS_PER_SLOT
            out[behind_start:] = 0.0
        return out

    def _select_multighost_obs_for_policy(self, mg_obs):
        if getattr(self, '_multighost_single_slot_obs', False):
            return collapse_multighost_obs_to_single_slot(mg_obs)
        return mg_obs

    def _sample_multighost_matchup_n(self) -> int:
        """Pick number of active ghosts for this episode (1v0 ~ 1vN_max).

        Default: uniform [n_min, max_n]. Override by config later (weighted by N).
        """
        import random as _r
        lo = max(0, int(self._multighost_n_min))
        hi = max(lo, int(self._multighost_max_n))
        return _r.randint(lo, hi)

    def _should_freeze_opponent_on_done(self, c, terminal_reason):
        if not self._freeze_opponents_on_done:
            return False
        if self._learner_car_idx < 0 or c == self._learner_car_idx:
            return False
        reason = str(terminal_reason or '')
        if not reason:
            return False
        if reason.startswith('lap_limit'):
            return False
        if reason in {
                'max_steps',
                'no_data',
                'error',
                'step_timeout',
                'sim_frozen',
                'periodic_restart',
        }:
            return False
        return True

    def _update_interaction_events(self, c, vinfo_map, ego_s_m, collision_event,
                                   off_course, wall_contact, terminated):
        """Track strict moving-pass / frozen-bypass confirmations.

        Returns a dict with step-level counters and reward bonuses.
        """
        if not self._multicar or self.n_cars <= 1:
            return {
                'dynamic_pass_step': 0,
                'frozen_bypass_step': 0,
                'dynamic_pass_bonus': 0.0,
                'frozen_bypass_bonus': 0.0,
            }

        tracker = self._interaction_trackers[c]
        seen = set()
        dynamic_step = 0
        frozen_step = 0
        clean = (not collision_event and not off_course and
                 not wall_contact and not terminated)
        deadband = float(self._interaction_cross_deadband_m)
        confirm_gap = float(self._interaction_confirm_gap_m)
        lateral_window = float(self._interaction_lateral_window_m)
        engage_min = float(self._interaction_engage_min_gap_m)
        engage_max = float(self._interaction_engage_max_gap_m)
        max_duration = max(5 * int(self._interaction_confirm_steps), 100)

        ego_vinfo = self._last_vinfos[c]
        if ego_vinfo is None:
            return {
                'dynamic_pass_step': 0,
                'frozen_bypass_step': 0,
                'dynamic_pass_bonus': 0.0,
                'frozen_bypass_bonus': 0.0,
            }

        for j in range(self.n_cars):
            if j == c or self._inactive[j]:
                tracker.pop(j, None)
                continue
            other = vinfo_map.get(self._entity_ids[j])
            if other is None:
                tracker.pop(j, None)
                continue
            seen.add(j)
            other_kind = 'frozen' if self._frozen_obstacles[j] else 'dynamic'
            other_s = self._last_progresses[j] * self._geo.total_length
            gap_m = _wrap_to_half(other_s - ego_s_m, self._geo.total_length)
            rel_x, rel_y = self._body_frame_offset(
                ego_vinfo, other['x'], other['y'])
            state = tracker.get(j)

            candidate = (
                gap_m >= engage_min and
                gap_m <= engage_max and
                abs(rel_y) <= lateral_window
            )

            if state is None:
                if candidate:
                    tracker[j] = {
                        'kind': other_kind,
                        'start_len': int(self._shared_episode_length(c)),
                        'crossed': False,
                        'confirm_steps': 0,
                    }
                continue

            if state.get('kind') != other_kind:
                if candidate:
                    tracker[j] = {
                        'kind': other_kind,
                        'start_len': int(self._shared_episode_length(c)),
                        'crossed': False,
                        'confirm_steps': 0,
                    }
                    state = tracker[j]
                else:
                    tracker.pop(j, None)
                    continue

            if not state.get('crossed', False):
                if gap_m < -deadband:
                    state['crossed'] = True
                    state['confirm_steps'] = 0
                elif (gap_m > engage_max + deadband or
                      abs(rel_y) > lateral_window * 1.5 or
                      (int(self._shared_episode_length(c)) - int(state.get('start_len', 0))) > max_duration):
                    tracker.pop(j, None)
            else:
                if clean and gap_m < -confirm_gap:
                    state['confirm_steps'] = int(state.get('confirm_steps', 0)) + 1
                    if state['confirm_steps'] >= int(self._interaction_confirm_steps):
                        if state['kind'] == 'dynamic':
                            dynamic_step += 1
                            self._episode_dynamic_passes[c] += 1
                        else:
                            frozen_step += 1
                            self._episode_frozen_bypasses[c] += 1
                        tracker.pop(j, None)
                elif gap_m > -deadband or not clean:
                    tracker.pop(j, None)

        stale = [j for j in tracker.keys() if j not in seen]
        for j in stale:
            tracker.pop(j, None)

        return {
            'dynamic_pass_step': int(dynamic_step),
            'frozen_bypass_step': int(frozen_step),
            'dynamic_pass_bonus': float(dynamic_step) * self._reward_dynamic_pass_bonus,
            'frozen_bypass_bonus': float(frozen_step) * self._reward_frozen_bypass_bonus,
        }

    def _build_multicar_obs(self, c, vinfo, progress, off_course, wall_contact,
                            opponent_vinfos, opp_s_ms, ego_s_m,
                            car_contact=False):
        """Build multicar obs according to the configured multicar mode."""
        ego_control_history = (
            list(self._steer_delta_histories[c]) +
            list(self._accel_histories[c])
        )
        if self._multicar_mode == 'freespace_703':
            return self._features[c].build_multicar_freespace(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=ego_s_m,
                track_length=self._geo.total_length,
            )
        if self._multicar_mode == 'mc7_direct_675':
            return self._features[c].build_multicar_mc7_direct675(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=ego_s_m,
                track_length=self._geo.total_length,
                ego_control_history=ego_control_history,
            )
        if self._multicar_mode == 'mc7_direct_657':
            return self._features[c].build_multicar_mc7_direct657(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=ego_s_m,
                track_length=self._geo.total_length,
            )
        if self._multicar_mode == 'mc7_direct_645':
            return self._features[c].build_multicar_mc7_direct(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=ego_s_m,
                track_length=self._geo.total_length,
            )
        if self._multicar_mode == 'mc7_phase1_639':
            return self._features[c].build_multicar_mc7_phase1(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                opp_s_ms=opp_s_ms,
                ego_s_m=ego_s_m,
                track_length=self._geo.total_length,
            )
        if self._multicar_mode == 'mc4_phase1_609':
            return self._features[c].build_multicar_mc4_phase1(
                vinfo, progress, self._shared_step_count(c), self._max_steps,
                self._prev_steers[c], self._prev_accels[c],
                is_off_course=off_course, is_wall_contact=wall_contact,
                opponent_vinfos=opponent_vinfos,
                ego_s_m=ego_s_m,
                opp_s_ms=opp_s_ms,
                track_length=self._geo.total_length,
            )
        return self._features[c].build_multicar(
            vinfo, progress, self._shared_step_count(c), self._max_steps,
            self._prev_steers[c], self._prev_accels[c],
            is_off_course=off_course, is_wall_contact=wall_contact,
            opponent_vinfos=opponent_vinfos,
            ego_s_m=ego_s_m,
            opp_s_ms=opp_s_ms,
            track_length=self._geo.total_length,
            car_contact=car_contact,
        )

    def teleport_cars_to_targets(self, targets_by_car, settle_steps=2,
                                 max_attempts=2, teleport_repeats=3,
                                 tolerance_m=5.0, prewait_all_stop=False,
                                 stop_speed_ms=0.5, stop_hold_steps=1,
                                 stop_timeout_steps=120):
        """Teleport-reset specified cars to explicit world targets.

        Args:
            targets_by_car: {car_idx: {'x', 'y', 'z', 'h'|'yaw_deg'}}

        Returns:
            {car_idx: (obs, info)} for all cars on success, or None on failure.
        """
        if not targets_by_car:
            return {}

        car_indices = sorted({int(c) for c in targets_by_car})
        targets = {}
        for c in car_indices:
            raw = dict(targets_by_car[c])
            if 'h' in raw:
                heading_rad = float(raw['h'])
            elif 'yaw_deg' in raw:
                heading_rad = math.radians(float(raw['yaw_deg']))
            else:
                heading_rad = 0.0
            targets[c] = {
                'x': float(raw['x']),
                'y': float(raw['y']),
                'z': float(raw['z']),
                'h': heading_rad,
            }
            for key in (
                    'manual_spawn_id', 'manual_spawn_name', 'manual_spawn_zone',
                    'spawn_source', 'spawn_lateral_offset_m',
                    'spawn_road_wheels_out', 'spawn_total_margin_m'):
                if key in raw:
                    targets[c][key] = raw[key]

        try:
            self._connect()
        except OSError:
            return None
        if not self._connected:
            return None

        vinfo_map = {}
        if prewait_all_stop:
            consecutive = 0
            for _ in range(max(1, stop_timeout_steps)):
                self._vinfo_drain_all()
                self._collisions.drain()
                for c in range(self.n_cars):
                    self._manuals[c].send(throttle=0.0, brake=1.0, steering=0.0)
                try:
                    self._fstep.step_and_save(1)
                except (ConnectionError, OSError) as e:
                    print(f'[Inst{self._instance_slot}] stop-wait fstep error: {e}',
                          flush=True)
                    return None
                time.sleep(0.005)
                vehicles = self._vinfo_recv_all(timeout=2.0)
                if vehicles:
                    vinfo_map = {v['id']: v for v in vehicles}
                    self._sync_after_external_step(vinfo_map)
                speeds = []
                for c in range(self.n_cars):
                    v = self._last_vinfos[c] or {}
                    vx = float(v.get('vx', 0.0))
                    vy = float(v.get('vy', 0.0))
                    vz = float(v.get('vz', 0.0))
                    speeds.append(math.sqrt(vx * vx + vy * vy + vz * vz))
                if speeds and all(speed <= stop_speed_ms for speed in speeds):
                    consecutive += 1
                    if consecutive >= max(1, stop_hold_steps):
                        break
                else:
                    consecutive = 0
        for _ in range(max(1, teleport_repeats)):
            for c in car_indices:
                if c >= len(self._manuals):
                    print(f'[teleport] inst={self._instance_slot} skip c={c}: '
                          f'_manuals_len={len(self._manuals)} n_cars={self.n_cars} '
                          f'car_indices={list(car_indices)}',
                          flush=True)
                    continue
                target = targets[c]
                self._manuals[c].send(throttle=0.0, brake=1.0, steering=0.0)
                self._send_transform(
                    c,
                    target['x'], target['y'], target['z'],
                    0.0, 0.0, math.degrees(target['h']), 0.0)

        for _ in range(max(0, int(settle_steps))):
            for c in car_indices:
                target = targets[c]
                self._manuals[c].send(throttle=0.0, brake=1.0, steering=0.0)
                self._send_transform(
                    c,
                    target['x'], target['y'], target['z'],
                    0.0, 0.0, math.degrees(target['h']), 0.0)
            try:
                self._fstep.step_and_save(1)
            except (ConnectionError, OSError) as e:
                print(f'[Inst{self._instance_slot}] respawn settle fstep error: {e}',
                      flush=True)
                return None
            time.sleep(0.002)

        # Final sync after the brake-held settle frames.
        self._vinfo_drain_all()
        self._collisions.drain()
        try:
            self._fstep.step_and_save(1)
        except (ConnectionError, OSError) as e:
            print(f'[Inst{self._instance_slot}] respawn fstep error: {e}',
                  flush=True)
            return None
        time.sleep(0.005)
        vehicles = self._vinfo_recv_all(timeout=1.0)
        if vehicles:
            vinfo_map = {v['id']: v for v in vehicles}
            self._sync_after_external_step(vinfo_map, skipped=car_indices)
        else:
            vinfo_map = {}

        for c in car_indices:
            ent = self._entity_ids[c]
            if ent not in vinfo_map and self._last_vinfos[c] is not None:
                vinfo_map[ent] = self._last_vinfos[c]

        self._freeze_count = 0
        self._last_vinfo_fingerprint = None
        results = {}
        for c in car_indices:
            self._inactive[c] = False
            vinfo = vinfo_map.get(self._entity_ids[c])
            obs, info = self._reset_car(c, vinfo)
            target = targets[c]
            info = dict(info)
            info['reset_via'] = 'teleport'
            info['reset_target'] = {
                'x': float(target['x']),
                'y': float(target['y']),
                'z': float(target['z']),
                'yaw_deg': float(math.degrees(target['h'])),
            }
            for key in (
                    'manual_spawn_id', 'manual_spawn_name', 'manual_spawn_zone',
                    'spawn_source', 'spawn_lateral_offset_m',
                    'spawn_road_wheels_out', 'spawn_total_margin_m'):
                if key in target:
                    info['reset_target'][key] = target[key]
            results[c] = (obs, info)
        for c in range(self.n_cars):
            if c in results:
                continue
            results[c] = self._snapshot_car(c)
        return results

    def respawn_done_cars(self, car_indices, settle_steps=15, max_attempts=2,
                          teleport_repeats=3, tolerance_m=5.0):
        """Teleport-reset done cars. Returns {car_idx: (obs, info)} or None."""
        car_indices = sorted({int(c) for c in car_indices})
        if not car_indices:
            return {}

        targets = self._sample_respawn_targets(car_indices)
        requested_all_cars = set(car_indices) == set(range(self.n_cars))
        if requested_all_cars:
            self._reset_instance_episode_counters()
        results = self.teleport_cars_to_targets(
            targets,
            settle_steps=settle_steps,
            max_attempts=max_attempts,
            teleport_repeats=teleport_repeats,
            tolerance_m=tolerance_m,
            prewait_all_stop=requested_all_cars,
        )
        if results is None:
            return None
        if self._static_task_enabled and requested_all_cars:
            for c, (obs, info) in list(results.items()):
                results[c] = (obs, self._decorate_static_reset_info(c, info))
        return results

    def _reset_car(self, c, vinfo):
        """Reset episode state for car c."""
        self._frozen_obstacles[c] = False
        self._ghost_brake_remaining[c] = 0
        if vinfo is None:
            return self._default_obs(), self._default_info()
        vinfo = self._sanitize_reset_vinfo_velocity(vinfo)

        if self.n_cars == 1:
            self._step_counts[c] = 0
            self._fractional_policy_step_idx = 0
        self._last_vinfos[c] = vinfo
        self._prev_steers[c] = 0.0
        self._prev_accels[c] = 0.0
        self._actual_steers[c] = 0.0
        self._actual_accels[c] = 0.5
        self._clear_raw_action_delay(c)
        self._steer_delta_histories[c] = [0.0, 0.0, 0.0]
        self._accel_histories[c] = [0.0, 0.0, 0.0]
        self._prev_positions[c] = (vinfo['x'], vinfo['y'])
        self._no_progress_counts[c] = 0
        self._stuck_counts[c] = 0
        self._off_track_counts[c] = 0
        self._wall_contact_counts[c] = 0
        yaw_deg = vinfo.get('rot_z', 0.0)
        self._last_track_sdfs[c] = float(np.max(
            self._geo.get_wheel_sdfs(vinfo['x'], vinfo['y'], yaw_deg)))
        self._last_total_area_sdfs[c] = float(np.max(
            self._geo.get_total_area_wheel_sdfs(vinfo['x'], vinfo['y'], yaw_deg)))
        self._wall_onset_counts_episode[c] = 0
        self._off_track_onset_counts_episode[c] = 0
        self._pos_stuck_anchors[c] = (vinfo['x'], vinfo['y'])
        self._pos_stuck_timers[c] = 0
        self._last_total_progress_ms[c] = 0.0
        self._episode_rewards[c] = 0.0
        if self.n_cars == 1:
            self._episode_lengths[c] = 0
        self._episode_counts[c] += 1
        self._interaction_trackers[c] = {}
        self._episode_dynamic_passes[c] = 0
        self._episode_frozen_bypasses[c] = 0
        self._last_collision_signatures[c] = ''
        self._recent_collision_targets[c] = {}

        # NPC speed cap (realcar mode only): sample per-respawn so each
        # frozen-opponent car has its own random max speed.
        if (self._multighost_realcar_mode
                and self._learner_car_idx >= 0
                and c != self._learner_car_idx
                and self._npc_speed_cap_max_kmh > 0.0):
            import random as _r
            self._npc_speed_caps[c] = _r.uniform(
                float(self._npc_speed_cap_min_kmh),
                float(self._npc_speed_cap_max_kmh))
        else:
            self._npc_speed_caps[c] = 0.0

        progress, idx = self._geo.get_track_progress_sequential(
            vinfo['x'], vinfo['y'], 0, window=len(self._geo._centerline)
        )
        n = self._geo.num_centerline_points
        if idx >= n - 3:
            d0 = np.sqrt(np.sum(
                (self._geo._centerline[0] - [vinfo['x'], vinfo['y']])**2))
            di = np.sqrt(np.sum(
                (self._geo._centerline[idx] - [vinfo['x'], vinfo['y']])**2))
            if abs(d0 - di) < 5.0:
                idx = 0
                progress = 0.0

        self._last_progresses[c] = progress
        self._last_cl_idxs[c] = idx
        self._spawn_progresses[c] = progress

        env_idx = self.env_start_idx + c
        if self._episode_counts[c] <= 3:
            print(f'[Inst{self._instance_slot}] SPAWN prog={progress:.3f} '
                  f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                  f'{self._entity_ids[c]} '
                  f'len={self._shared_step_count(c)}', flush=True)

        control_dt = self._average_policy_dt_s()
        self._features[c].reset(dt=control_dt)
        self._rewards[c].reset(spawn_progress=progress, dt=control_dt)
        self._clear_pairwise_reward_history()

        if self._multicar:
            obs = self._build_multicar_obs(
                c, vinfo, progress, False, False,
                opponent_vinfos=[],
                opp_s_ms=[],
                ego_s_m=0.0,
                car_contact=False,
            )
        else:
            obs = self._build_base_obs(
                c,
                vinfo, progress, 0, self._max_steps,
                0.0, 0.0, is_off_course=False, is_wall_contact=False,
            )

        # Ghost: reset episode buffers and append ghost obs
        if (self._ghost is not None and
                (self._learner_car_idx < 0 or c == self._learner_car_idx)):
            self._ghost.reset_episode()
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
            ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
            ph_obs = self._ghost.get_obs(
                float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                float(progress), ego_lat, ego_v_fwd)
            obs = np.concatenate([obs, np.array(ph_obs, dtype=np.float32)])

        # Multi-ghost: reset, sample matchup N, append 126-dim obs
        if self._multighost_realcar_mode:
            # realcar still drives multi_ghost so virtual ghosts share the
            # 14-slot opp grid alongside the real NPCs.
            if (self._multighost is not None and
                    (self._learner_car_idx < 0
                     or c == self._learner_car_idx)):
                self._multighost.reset_episode()
                n = self._sample_multighost_matchup_n()
                self._multighost.set_active_n_ghosts(n)
                self._seed_manual_spawn_static_ghost_if_ready(c, vinfo)
                self._seed_rolling_static_ghost_ahead_if_ready(c, vinfo, reason='reset')
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            mg_obs = self._build_realcar_ghost_obs_for_car(
                c, vinfo, progress, ego_yaw_rad)
            mg_obs = self._select_multighost_obs_for_policy(mg_obs)
            obs = np.concatenate([obs, mg_obs.astype(np.float32)])
        elif (self._multighost is not None and
                (self._learner_car_idx < 0 or c == self._learner_car_idx)):
            self._multighost.reset_episode()
            n = self._sample_multighost_matchup_n()
            self._multighost.set_active_n_ghosts(n)
            self._seed_manual_spawn_static_ghost_if_ready(c, vinfo)
            self._seed_rolling_static_ghost_ahead_if_ready(c, vinfo, reason='reset')
            ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
            ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
            ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
            ego_v_lat = float(vinfo.get('vy', 0.0) or 0.0)
            tdx, tdy = self._geo.get_track_direction(
                float(vinfo['x']), float(vinfo['y']))
            ego_tangent = math.atan2(tdy, tdx)
            mg_obs = self._multighost.get_obs(
                float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                float(progress), ego_lat, ego_v_fwd, ego_v_lat,
                ego_track_tangent_rad=ego_tangent)
            # No mask at reset (slots all empty until first update tick anyway)
            mg_obs = self._select_multighost_obs_for_policy(mg_obs)
            obs = np.concatenate([obs, mg_obs.astype(np.float32)])
        obs = self._append_slip_estimator_obs(c, obs, vinfo)
        self._maybe_log_slip_dataset(c, vinfo)

        if obs.shape[0] != self._obs_dim:
            print(f'[_reset_car DBG] inst={self._instance_slot} c={c} '
                  f'obs.shape={obs.shape} expected={self._obs_dim} '
                  f'ghost={self._ghost is not None} '
                  f'multighost={self._multighost is not None} '
                  f'learner_idx={self._learner_car_idx}', flush=True)

        info = self._make_info(c, vinfo, progress)
        return obs, info

    @staticmethod
    def _make_control_record(steer, throttle, brake, raw_delta, accel_raw):
        return {
            'steer': float(steer),
            'throttle': float(throttle),
            'brake': float(brake),
            'raw_delta': float(raw_delta),
            'accel_raw': float(accel_raw),
        }

    def _clear_raw_action_delay(self, c):
        self._policy_action_pending[c] = []
        self._policy_action_current_age_steps[c] = 0
        self._last_policy_action_delay_steps[c] = 0
        self._last_policy_action_age_steps[c] = 0
        self._last_policy_action_ready_missed[c] = 0
        self._last_policy_action_used_fallback[c] = 0
        self._last_policy_action_dropped_stale[c] = 0
        self._policy_action_next_seq[c] = 0
        self._policy_action_last_applied_seq[c] = -1
        self._raw_control_pending[c] = []
        self._raw_tick_control_sequences[c] = []
        self._raw_tick_control_delay_ticks[c] = 0
        self._last_raw_action_delay_ticks[c] = 0
        self._last_action_stale_ticks[c] = 0
        self._last_action_age_ticks[c] = 0
        self._last_action_ready_missed[c] = 0
        self._last_used_fallback_action[c] = 0
        self._prev_applied_deltas[c] = 0.0
        self._prev_applied_accels[c] = 0.0
        self._raw_control_current[c] = self._make_control_record(
            steer=0.0, throttle=0.0, brake=1.0,
            raw_delta=0.0, accel_raw=0.0)
        self._raw_control_current_age_ticks[c] = 0
        self._raw_control_latest_ready[c] = None
        self._raw_control_latest_ready_age_ticks[c] = 0

    def _send_control_record(self, c, control, age_ticks=0):
        self._manuals[c].send(
            throttle=control['throttle'],
            brake=control['brake'],
            steering=control['steer'])
        self._actual_steers[c] = float(control['steer'])
        self._actual_accels[c] = float(control['accel_raw'])
        self._prev_applied_deltas[c] = float(control['raw_delta'])
        self._prev_applied_accels[c] = float(control['accel_raw'])
        self._raw_control_current[c] = dict(control)
        self._raw_control_current_age_ticks[c] = max(0, int(age_ticks))

    def _sample_raw_action_delay_ticks(self):
        if (not self._raw_action_delay_enabled
                or np.random.random() >= self._raw_action_delay_prob):
            return 0
        if self._raw_action_delay_max_ticks <= self._raw_action_delay_min_ticks:
            return int(self._raw_action_delay_min_ticks)
        return int(np.random.randint(
            self._raw_action_delay_min_ticks,
            self._raw_action_delay_max_ticks + 1))

    def _next_policy_fstep_count(self):
        if self._timing_mode != 'fractional_sensor_policy':
            return max(1, int(self._policy_hold_steps))

        idx = int(self._fractional_policy_step_idx)
        ratio = self._sim_tick_hz / max(float(self._policy_hz), 1e-6)
        prev_tick = int(math.ceil(idx * ratio - 1e-12))
        next_tick = int(math.ceil((idx + 1) * ratio - 1e-12))
        self._fractional_policy_step_idx = idx + 1
        return max(1, next_tick - prev_tick)

    def _average_policy_dt_s(self):
        if self._timing_mode == 'fractional_sensor_policy':
            return 1.0 / max(float(self._policy_hz), 1e-6)
        return float(self._policy_hold_steps) / max(float(self._sim_fps), 1.0)

    def _last_control_dt_s(self):
        return float(getattr(self, '_last_fstep_count', 1)) / max(float(self._sim_fps), 1.0)

    def _sample_policy_action_delay_steps(self):
        if (not self._policy_action_delay_enabled
                or np.random.random() >= self._policy_action_delay_prob):
            return 0
        tail_enabled = self._policy_action_delay_tail_max_steps > 0
        if (tail_enabled
                and self._policy_action_delay_tail_prob > 0.0
                and np.random.random() < self._policy_action_delay_tail_prob):
            lo = self._policy_action_delay_tail_min_steps
            hi = self._policy_action_delay_tail_max_steps
        else:
            lo = self._policy_action_delay_min_steps
            hi = self._policy_action_delay_max_steps
        if hi <= lo:
            return int(lo)
        return int(np.random.randint(lo, hi + 1))

    def _select_policy_step_control_record(self, c, target_control):
        if not self._policy_action_delay_enabled:
            self._policy_action_pending[c] = []
            self._policy_action_current_age_steps[c] = 0
            self._last_policy_action_delay_steps[c] = 0
            self._last_policy_action_age_steps[c] = 0
            self._last_policy_action_ready_missed[c] = 0
            self._last_policy_action_used_fallback[c] = 0
            self._last_policy_action_dropped_stale[c] = 0
            return target_control

        self._policy_action_current_age_steps[c] += 1

        if self._policy_action_delay_mode == 'late_apply':
            ready_control = None
            ready_age_steps = 0
            next_pending = []
            for item in self._policy_action_pending[c]:
                item['age'] = int(item.get('age', 0)) + 1
                item['remaining'] = int(item.get('remaining', 0)) - 1
                if item['remaining'] <= 0:
                    ready_control = dict(item['control'])
                    ready_age_steps = int(item['age'])
                else:
                    next_pending.append(item)

            delay_steps = self._sample_policy_action_delay_steps()
            self._last_policy_action_delay_steps[c] = int(delay_steps)
            if delay_steps <= 0:
                ready_control = dict(target_control)
                ready_age_steps = 0
            else:
                next_pending.append({
                    'remaining': int(delay_steps),
                    'age': 0,
                    'control': dict(target_control),
                })
            self._policy_action_pending[c] = next_pending

            if ready_control is None:
                selected = dict(self._raw_control_current[c])
                age_steps = int(self._policy_action_current_age_steps[c])
                self._last_policy_action_ready_missed[c] = 1
                self._last_policy_action_used_fallback[c] = 1
            else:
                selected = ready_control
                age_steps = int(ready_age_steps)
                self._policy_action_current_age_steps[c] = max(0, age_steps)
                self._last_policy_action_ready_missed[c] = 0
                self._last_policy_action_used_fallback[c] = 0

            self._last_policy_action_dropped_stale[c] = 0
            self._last_policy_action_age_steps[c] = max(0, int(age_steps))
            return selected

        last_applied_seq = int(self._policy_action_last_applied_seq[c])
        ready_items = []
        dropped_stale = 0
        next_pending = []
        for item in self._policy_action_pending[c]:
            item['age'] = int(item.get('age', 0)) + 1
            item['remaining'] = int(item.get('remaining', 0)) - 1
            seq = int(item.get('seq', -1))
            if item['remaining'] <= 0:
                if seq > last_applied_seq:
                    ready_items.append(item)
                else:
                    dropped_stale += 1
            else:
                next_pending.append(item)

        action_seq = int(self._policy_action_next_seq[c])
        self._policy_action_next_seq[c] = action_seq + 1
        delay_steps = self._sample_policy_action_delay_steps()
        self._last_policy_action_delay_steps[c] = int(delay_steps)
        if delay_steps <= 0:
            ready_items.append({
                'seq': action_seq,
                'age': 0,
                'control': dict(target_control),
            })
        else:
            next_pending.append({
                'seq': action_seq,
                'remaining': int(delay_steps),
                'age': 0,
                'control': dict(target_control),
            })

        if ready_items:
            selected_item = max(
                ready_items,
                key=lambda item: int(item.get('seq', -1)))
            selected_seq = int(selected_item.get('seq', -1))
            dropped_stale += sum(
                1 for item in ready_items
                if int(item.get('seq', -1)) != selected_seq)
            kept_pending = []
            for item in next_pending:
                if int(item.get('seq', -1)) > selected_seq:
                    kept_pending.append(item)
                else:
                    dropped_stale += 1
            next_pending = kept_pending
            selected = dict(selected_item['control'])
            age_steps = int(selected_item.get('age', 0))
            self._policy_action_last_applied_seq[c] = selected_seq
            self._policy_action_current_age_steps[c] = max(0, age_steps)
            self._last_policy_action_ready_missed[c] = 0
            self._last_policy_action_used_fallback[c] = 0
        else:
            selected = dict(self._raw_control_current[c])
            age_steps = int(self._policy_action_current_age_steps[c])
            self._last_policy_action_ready_missed[c] = 1
            self._last_policy_action_used_fallback[c] = 1

        self._policy_action_pending[c] = next_pending
        self._last_policy_action_dropped_stale[c] = int(dropped_stale)
        self._last_policy_action_age_steps[c] = max(0, int(age_steps))
        return selected

    def _queue_or_send_control_record(self, c, control, delay_ticks=None):
        if not self._raw_action_delay_enabled:
            self._last_raw_action_delay_ticks[c] = 0
            self._last_action_stale_ticks[c] = 0
            self._send_control_record(c, control)
            return
        if delay_ticks is None:
            delay_ticks = self._sample_raw_action_delay_ticks()
        self._last_raw_action_delay_ticks[c] = int(delay_ticks)
        if self._raw_action_delay_mode == 'skip_on_delay' and delay_ticks > 0:
            self._last_action_stale_ticks[c] = max(
                1, int(getattr(self, '_pending_fstep_count',
                               self._policy_hold_steps) or 1))
            return
        self._last_action_stale_ticks[c] = int(max(0, delay_ticks))
        self._raw_control_pending[c].append({
            'remaining': int(delay_ticks),
            'control': dict(control),
        })

    @staticmethod
    def _interpolate_control_record(start, target, step_idx, total_steps):
        if total_steps <= 1:
            return dict(target)
        alpha = float(step_idx + 1) / float(total_steps)
        steer = float(start['steer']) + alpha * (
            float(target['steer']) - float(start['steer']))
        return {
            **target,
            'steer': float(np.clip(steer, -1.0, 1.0)),
        }

    def _set_raw_tick_control_sequence(self, c, target_control, fstep_count):
        fstep_count = max(1, int(fstep_count))
        if self._fixed_step_steer_interp != 'linear' or fstep_count <= 1:
            self._raw_tick_control_sequences[c] = []
            self._raw_tick_control_delay_ticks[c] = 0
            self._queue_or_send_control_record(c, target_control)
            return

        start_control = dict(self._raw_control_current[c])
        self._raw_tick_control_sequences[c] = [
            self._interpolate_control_record(
                start_control,
                target_control,
                step_idx=i,
                total_steps=fstep_count,
            )
            for i in range(fstep_count)
        ]
        delay_ticks = self._sample_raw_action_delay_ticks()
        self._raw_tick_control_delay_ticks[c] = int(delay_ticks)
        self._last_raw_action_delay_ticks[c] = int(delay_ticks)
        if self._raw_action_delay_mode == 'skip_on_delay' and delay_ticks > 0:
            self._raw_tick_control_sequences[c] = []
            self._raw_tick_control_delay_ticks[c] = 0
            self._last_action_stale_ticks[c] = fstep_count
        else:
            self._last_action_stale_ticks[c] = int(max(0, delay_ticks))

    def _submit_latest_ready_boundary_control(self, c, target_control):
        delay_ticks = self._sample_raw_action_delay_ticks()
        self._last_raw_action_delay_ticks[c] = int(delay_ticks)
        self._last_action_ready_missed[c] = 1 if delay_ticks > 0 else 0

        if delay_ticks <= 0:
            self._raw_control_pending[c] = []
            self._raw_control_latest_ready[c] = None
            self._raw_control_latest_ready_age_ticks[c] = 0
            self._last_action_stale_ticks[c] = 0
            self._last_action_age_ticks[c] = 0
            self._last_used_fallback_action[c] = 0
            self._send_control_record(c, target_control, age_ticks=0)
            return

        self._raw_control_pending[c] = [{
            'remaining': int(delay_ticks),
            'age': 0,
            'control': dict(target_control),
        }]

        if self._raw_control_latest_ready[c] is not None:
            selected = dict(self._raw_control_latest_ready[c])
            age_ticks = int(self._raw_control_latest_ready_age_ticks[c])
            self._raw_control_latest_ready[c] = None
            self._raw_control_latest_ready_age_ticks[c] = 0
        else:
            selected = dict(self._raw_control_current[c])
            age_ticks = int(self._raw_control_current_age_ticks[c])

        self._last_action_stale_ticks[c] = max(0, int(age_ticks))
        self._last_action_age_ticks[c] = max(0, int(age_ticks))
        self._last_used_fallback_action[c] = 1
        self._send_control_record(c, selected, age_ticks=age_ticks)

    def _submit_policy_control_record(self, c, target_control, fstep_count):
        target_control = self._select_policy_step_control_record(
            c, target_control)
        if (self._raw_action_delay_enabled
                and self._raw_action_delay_mode == 'latest_ready'):
            self._raw_tick_control_sequences[c] = []
            self._raw_tick_control_delay_ticks[c] = 0
            self._submit_latest_ready_boundary_control(c, target_control)
            return
        self._set_raw_tick_control_sequence(c, target_control, fstep_count)

    def _advance_latest_ready_delays_for_tick(self):
        for c in range(self.n_cars):
            if self._inactive[c]:
                self._clear_raw_action_delay(c)
                continue
            self._raw_control_current_age_ticks[c] += 1
            if self._raw_control_latest_ready[c] is not None:
                self._raw_control_latest_ready_age_ticks[c] += 1

            pending = self._raw_control_pending[c]
            if not pending:
                continue
            next_pending = []
            for item in pending:
                item['age'] = int(item.get('age', 0)) + 1
                item['remaining'] = int(item.get('remaining', 0)) - 1
                if item['remaining'] <= 0:
                    self._raw_control_latest_ready[c] = dict(item['control'])
                    self._raw_control_latest_ready_age_ticks[c] = int(item['age'])
                else:
                    next_pending.append(item)
            self._raw_control_pending[c] = next_pending

    def _submit_raw_tick_controls_for_tick(self, tick_idx):
        for c in range(self.n_cars):
            if self._inactive[c]:
                self._clear_raw_action_delay(c)
                continue
            sequence = self._raw_tick_control_sequences[c]
            if not sequence:
                continue
            idx = min(int(tick_idx), len(sequence) - 1)
            self._queue_or_send_control_record(
                c,
                sequence[idx],
                delay_ticks=self._raw_tick_control_delay_ticks[c],
            )

    def _apply_raw_delayed_controls_for_tick(self):
        for c in range(self.n_cars):
            if self._inactive[c]:
                self._clear_raw_action_delay(c)
                continue
            pending = self._raw_control_pending[c]
            if not pending:
                continue
            ready_control = None
            next_pending = []
            for item in pending:
                remaining = int(item.get('remaining', 0))
                if remaining <= 0:
                    ready_control = item['control']
                else:
                    item['remaining'] = remaining - 1
                    next_pending.append(item)
            self._raw_control_pending[c] = next_pending
            if ready_control is not None:
                self._send_control_record(c, ready_control)

    def _phase_send_controls(self, actions):
        """Phase 1: drain stale data + send ManualControl to all cars.

        Catches transport errors per-instance: on timeout/connection failure
        marks this instance as _dead so the outer ThreadPool.map call doesn't
        cascade to kill the entire training loop. Watchdog thread will
        attempt to reconnect asynchronously.
        """
        try:
            self._phase_send_controls_inner(actions)
        except (TimeoutError, ConnectionError, OSError) as e:
            if not self._dead:
                print(f'[Watchdog] Inst{self._instance_slot} marked dead in '
                      f'send_controls: {e}', flush=True)
            self._dead = True
            self._connected = False

    def _phase_send_controls_inner(self, actions):
        self._vinfo_drain_all()
        self._collisions.drain()
        self._pending_fstep_count = self._next_policy_fstep_count()
        for c in range(self.n_cars):
            if self._inactive[c]:
                self._clear_raw_action_delay(c)
                continue
            if self._frozen_obstacles[c]:
                self._prev_steers[c] = 0.0
                self._prev_accels[c] = -1.0
                self._clear_raw_action_delay(c)
                self._send_control_record(
                    c,
                    self._make_control_record(
                        steer=0.0, throttle=0.0, brake=1.0,
                        raw_delta=0.0, accel_raw=-1.0),
                )
                continue
            if self._static_task_enabled and c != self._learner_car_idx:
                self._prev_accels[c] = -1.0
                self._clear_raw_action_delay(c)
                self._send_control_record(
                    c,
                    self._make_control_record(
                        steer=0.0, throttle=0.0, brake=1.0,
                        raw_delta=0.0, accel_raw=-1.0),
                )
                continue
            raw_delta = np.clip(float(actions[c][0]), -1.0, 1.0)
            steer = self._prev_steers[c] + raw_delta * self._delta_steer_scale
            steer = np.clip(steer, -1.0, 1.0)
            if self._steer_only:
                last_v = self._last_vinfos[c]
                if last_v:
                    spd_ms = math.sqrt(last_v['vx']**2 + last_v['vy']**2 + last_v['vz']**2)
                    throttle, brake = self._curvature_speed_control(
                        self._last_cl_idxs[c], spd_ms)
                else:
                    throttle, brake = 0.5, 0.0
                throttle, brake = self._apply_learner_speed_governor(
                    c, last_v, throttle, brake)
                throttle, brake = self._apply_npc_speed_governor(
                    c, last_v, throttle, brake)
                throttle, brake = self._apply_ghost_collision_brake(
                    c, throttle, brake)
                accel_applied = throttle - brake
                self._prev_accels[c] = accel_applied
                self._submit_policy_control_record(
                    c,
                    self._make_control_record(
                        steer=steer, throttle=throttle, brake=brake,
                        raw_delta=raw_delta, accel_raw=accel_applied),
                    self._pending_fstep_count,
                )
                continue
            accel_raw = float(actions[c][1])
            last_v = self._last_vinfos[c]
            if last_v and accel_raw > 0:
                spd = math.sqrt(last_v['vx']**2 + last_v['vy']**2 + last_v['vz']**2) * 3.6
                if spd > self.MAX_SPEED_KMH:
                    accel_raw = 0.0
            throttle = 0.0
            brake = 0.0
            if accel_raw >= 0:
                throttle = max(self.IDLE_THROTTLE, accel_raw)
            else:
                brake = -accel_raw
            throttle, brake = self._apply_learner_speed_governor(
                c, last_v, throttle, brake)
            throttle, brake = self._apply_npc_speed_governor(
                c, last_v, throttle, brake)
            throttle, brake = self._apply_ghost_collision_brake(
                c, throttle, brake)
            self._submit_policy_control_record(
                c,
                self._make_control_record(
                    steer=steer, throttle=throttle, brake=brake,
                    raw_delta=raw_delta, accel_raw=accel_raw),
                self._pending_fstep_count,
            )

    def _apply_ghost_collision_brake(self, c, throttle, brake):
        """Force throttle=0 / brake=1 for a few steps after a ghost collision.
        Mirrors paper Lee 2025's physical penalty: ghost is virtual but the
        ego still cannot profit from smashing through, because impact
        physically stops the car. Steer is untouched so the ego can still
        recover its line. Counter is set in step() right after ghost
        step_reward() flags ghost_collision=1.
        """
        if (self._ghost is not None
                and self._ghost_collision_brake_steps > 0
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
                and self._ghost_brake_remaining[c] > 0):
            self._ghost_brake_remaining[c] -= 1
            return 0.0, 1.0
        return throttle, brake

    def _apply_learner_speed_governor(self, c, last_v, throttle, brake):
        """Learner-only soft speed governor.

        - below cap: unchanged
        - cap < speed <= cap+coast_band: throttle cut to 0, coast
        - above cap+coast_band: throttle cut to 0, proportional brake up to 1.0
        """
        if self._learner_car_idx < 0 or c != self._learner_car_idx:
            return float(throttle), float(brake)
        cap_kmh = float(self._learner_speed_cap_kmh)
        if cap_kmh <= 0.0 or last_v is None:
            return float(throttle), float(brake)

        spd_kmh = math.sqrt(
            last_v['vx']**2 + last_v['vy']**2 + last_v['vz']**2
        ) * 3.6
        coast_band = max(0.0, float(self._learner_speed_cap_coast_band_kmh))
        brake_band = max(1e-6, float(self._learner_speed_cap_brake_band_kmh))
        coast_hi = cap_kmh + coast_band

        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        if spd_kmh <= cap_kmh:
            return throttle, brake
        if spd_kmh <= coast_hi:
            return 0.0, brake

        extra = spd_kmh - coast_hi
        governor_brake = float(np.clip(extra / brake_band, 0.0, 1.0))
        return 0.0, max(brake, governor_brake)

    def _maybe_teleport_far_npcs(self, mc_s_ms):
        """Realcar mode: teleport NPCs that have fallen too far behind ego
        back into ego's lookahead window - gives the learner a steady stream
        of overtake targets and mirrors multi_ghost's distance-based respawn.

        Trigger: long_diff = wrap(npc_s - ego_s) < -npc_teleport_behind_m
        (NPC is more than a fixed distance behind ego, independent of speed).
        Action: teleport to ego_progress + U(0.5R, 1.0R) ahead, lateral
        nudge 짹0.45 m, cooldown to suppress oscillation.
        """
        if (mc_s_ms is None
                or self._learner_car_idx < 0
                or self.n_cars < 2):
            return
        ego = int(self._learner_car_idx)
        ego_v = self._last_vinfos[ego] if ego < len(self._last_vinfos) else None
        if ego_v is None or self._inactive[ego]:
            return
        ego_speed = float(ego_v.get('vx', 0.0) or 0.0)
        radius_m = max(
            abs(ego_speed) * float(self._ghost_radius_factor_s),
            float(self._ghost_radius_floor_m),
        )
        track_len = max(float(self._geo.total_length), 1.0)
        ego_s = float(mc_s_ms[ego])
        ego_progress = (ego_s / track_len) if track_len > 0 else 0.0

        import random as _r
        for c in range(self.n_cars):
            if c == ego or self._inactive[c]:
                continue
            if self._npc_teleport_cooldowns[c] > 0:
                self._npc_teleport_cooldowns[c] -= 1
                continue
            npc_s = float(mc_s_ms[c])
            long_diff = _wrap_to_half_static(npc_s - ego_s, track_len)
            trigger_behind_m = max(0.0, float(self._npc_teleport_behind_m))
            if trigger_behind_m <= 0.0:
                continue
            if long_diff >= -trigger_behind_m:
                continue  # NPC still inside behind threshold (or ahead)
            spawn_d_m = _r.uniform(
                radius_m * float(self._npc_teleport_min_factor),
                radius_m * float(self._npc_teleport_max_factor),
            )
            new_progress = (ego_progress + spawn_d_m / track_len) % 1.0
            try:
                tgt = self._coords_at_progress(
                    new_progress,
                    lateral_offset_m=_r.uniform(-0.45, 0.45))
                self._send_transform(
                    c, tgt['x'], tgt['y'], tgt['z'],
                    roll=0.0, pitch=0.0,
                    yaw=math.degrees(float(tgt.get('h', 0.0))),
                    steer=0.0)
                self._npc_teleport_cooldowns[c] = (
                    int(self._npc_teleport_cooldown_steps))
                self._set_progress_hint(c, new_progress)
                self._clear_pairwise_reward_history()
                # Re-sample speed cap so the post-teleport NPC pace is
                # randomised again (matches the per-respawn convention).
                if self._npc_speed_cap_max_kmh > 0.0:
                    self._npc_speed_caps[c] = _r.uniform(
                        float(self._npc_speed_cap_min_kmh),
                        float(self._npc_speed_cap_max_kmh))
                print(
                    f'[Inst{self._instance_slot}] NPC_TELEPORT car_idx={c} '
                    f'long_diff={long_diff:.0f}m '
                    f'thresh={trigger_behind_m:.0f}m ??ahead {spawn_d_m:.0f}m '
                    f'new_prog={new_progress:.3f} cap={self._npc_speed_caps[c]:.0f}km/h',
                    flush=True)
            except Exception as e:
                print(f'[Inst{self._instance_slot}] NPC teleport failed '
                      f'for c={c}: {e}', flush=True)

    def _apply_npc_speed_governor(self, c, last_v, throttle, brake):
        """NPC soft speed governor for realcar mode opponents.

        Uses self._npc_speed_caps[c] which is sampled per-respawn from
        [npc_speed_cap_min_kmh, npc_speed_cap_max_kmh] (default 100..150).
        Coast / brake bands match the learner governor.
        """
        if self._learner_car_idx < 0 or c == self._learner_car_idx:
            return float(throttle), float(brake)
        cap_kmh = float(self._npc_speed_caps[c])
        if cap_kmh <= 0.0 or last_v is None:
            return float(throttle), float(brake)

        spd_kmh = math.sqrt(
            last_v['vx']**2 + last_v['vy']**2 + last_v['vz']**2
        ) * 3.6
        coast_band = max(0.0, float(self._learner_speed_cap_coast_band_kmh))
        brake_band = max(1e-6, float(self._learner_speed_cap_brake_band_kmh))
        coast_hi = cap_kmh + coast_band

        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        if spd_kmh <= cap_kmh:
            return throttle, brake
        if spd_kmh <= coast_hi:
            return 0.0, brake

        extra = spd_kmh - coast_hi
        governor_brake = float(np.clip(extra / brake_band, 0.0, 1.0))
        return 0.0, max(brake, governor_brake)

    def _phase_advance_sim(self):
        """Phase 2: fstep Step + SaveData. Returns error results or None."""
        fstep_count = max(1, int(getattr(self, '_pending_fstep_count', 1) or 1))
        try:
            if (self._raw_action_delay_enabled
                    and self._raw_action_delay_mode == 'latest_ready'):
                for _ in range(fstep_count):
                    self._fstep.step(1)
                    self._advance_latest_ready_delays_for_tick()
                self._fstep.savedata()
            elif self._raw_action_delay_enabled or self._fixed_step_steer_interp == 'linear':
                for tick_idx in range(fstep_count):
                    self._submit_raw_tick_controls_for_tick(tick_idx)
                    self._apply_raw_delayed_controls_for_tick()
                    self._fstep.step(1)
                self._fstep.savedata()
            else:
                self._fstep.step_and_save(fstep_count)
            self._last_fstep_count = fstep_count
            self._consecutive_errors = 0
            return None
        except (ConnectionError, OSError) as e:
            self._consecutive_errors += 1
            if self._consecutive_errors <= 3 or self._consecutive_errors % 200 == 0:
                print(f'[Inst{self._instance_slot}] fstep error '
                      f'({self._consecutive_errors}x): {e}', flush=True)
            self._fstep.close()
            self._connected = False
            if self._consecutive_errors >= 10:
                self._dead = True
                print(f'[Inst{self._instance_slot}] DEAD after '
                      f'{self._consecutive_errors} errors', flush=True)
            return [(self._default_obs(), 0.0, True,
                     {**self._default_info(), 'terminal_reason': 'no_data'})
                    for _ in range(self.n_cars)]

    def step(self, actions):
        """Step all cars: send controls -> fstep -> distribute VehicleInfo.

        Args:
            actions: (n_cars, 2) array of [steer, accel]

        Returns:
            list of (obs, reward, done, info) per car
        """
        if self._dead:
            time.sleep(0.5)
            dead_info = {**self._default_info(),
                         'inactive': True, 'dead': True,
                         'terminal_reason': 'inst_dead'}
            return [(self._default_obs(), 0.0, False, dead_info)
                    for _ in range(self.n_cars)]

        # Async reset completed - reconnect from main thread (no race condition)
        if self._reset_ready:
            self._reset_ready = False
            self._resetting = False
            try:
                if self._native_ctrl_port is not None:
                    self._fstep = NativeFstepClient(
                        host=self._sim_host,
                        port=self._native_ctrl_port,
                        hub=self._native_hub,
                    )
                else:
                    self._fstep = FstepClient(
                        host=self._sim_host,
                        port=self._fstep_port,
                    )
                self._connected = False
                self._connect()
                self._vinfo_drain_all()
                self._collisions.drain()
                vinfo_map = self._get_vinfo_all()
                for c in range(self.n_cars):
                    self._inactive[c] = False
                    self._reset_car(
                        c, vinfo_map.get(self._entity_ids[c])
                        if vinfo_map else None)
                self._refresh_camera_cache(timeout=1.0)
                print(f'[Inst{self._instance_slot}] reconnected OK.',
                      flush=True)
            except Exception as e:
                print(f'[Inst{self._instance_slot}] reconnect failed: {e}',
                      flush=True)

        # Async reset in progress - return skip results (don't block)
        if self._resetting:
            return [(self._default_obs(), 0.0, False,
                     {**self._default_info(), 'inactive': True,
                      'resetting': True})
                    for _ in range(self.n_cars)]

        self._total_step_count += 1

        # Periodic restart: unstick all cars
        if (self._restart_interval > 0 and
                self._total_step_count % self._restart_interval == 0):
            print(f'[Inst{self._instance_slot}] Periodic restart at step '
                  f'{self._total_step_count}', flush=True)
            self._freeze_count = 0
            self._last_vinfo_fingerprint = None
            vinfo_map = self._harness_reset()
            results = []
            for c in range(self.n_cars):
                obs, info = self._reset_car(
                    c, vinfo_map.get(self._entity_ids[c]) if vinfo_map else None)
                results.append(
                    (obs, 0.0, True,
                     {**info, 'terminal_reason': 'periodic_restart'}))
            return results

        if not self._connected:
            try:
                self._connect()
            except OSError:
                return [(self._default_obs(), 0.0, True,
                         {**self._default_info(), 'terminal_reason': 'no_data'})
                        for _ in range(self.n_cars)]

        # Phased step: send ??advance ??read
        # If _phased_done is set, send+advance were already called externally
        if not getattr(self, '_phased_done', False):
            self._phase_send_controls(actions)
            err = self._phase_advance_sim()
            if err is not None:
                return err
        self._phased_done = False
        if self.n_cars > 1:
            self._instance_step_count += 1
            self._instance_episode_length += 1

        # 4. Read fresh VehicleInfo (triggered by SaveData)
        # NOTE: TCP fstep is synchronous - savedata returns after sim has
        # broadcast VehicleInfo UDP, so the 2ms UDP-arrival sleep is no
        # longer needed (was a UDP-era timing assumption).
        vehicles = self._vinfo_recv_all(timeout=0.5)
        vinfo_map = {v['id']: v for v in vehicles}
        collision_map = {}
        if self.n_cars > 1:
            # Always collect car-to-car collision events in multicar mode.
            # Immediate termination is controlled separately by
            # self._terminate_on_collision below.
            collision_map = self._collect_car_collisions(timeout=0.02)
        self._refresh_camera_cache(timeout=0.05 if any(f is None for f in self._latest_camera_frames) else 0.0)

        # 4a. Freeze detection: sim crashes cause stale VehicleInfo
        if vehicles:
            fp = tuple((v['id'], round(v['x'], 1), round(v['y'], 1),
                        round(v['vx'], 2), round(v['vy'], 2))
                       for v in vehicles)
            if fp == self._last_vinfo_fingerprint:
                self._freeze_count += 1
                if self._freeze_count >= self._freeze_threshold:
                    # Log freeze context + step_index for diagnosis
                    step_idx = -1
                    try:
                        status = self._fstep.get_status()
                        step_idx = status.get('step_index', -1)
                    except Exception:
                        pass
                    for v in vehicles:
                        spd = math.sqrt(v['vx']**2+v['vy']**2+v['vz']**2)*3.6
                        try:
                            dl, dr = self._geo.get_wall_distances(v['x'], v['y'])
                            wall = min(dl, dr)
                        except Exception:
                            wall = -1
                        off = self._geo.is_off_course(v['x'], v['y'])
                        print(f'[Inst{self._instance_slot}] SIM FROZEN '
                              f'({self._freeze_count} steps) '
                              f'pos=({v["x"]:.0f},{v["y"]:.0f}) '
                              f'spd={spd:.1f}km/h wall={wall:.1f}m '
                              f'off={off} step_idx={step_idx}',
                              flush=True)
                    self._freeze_count = 0
                    self._last_vinfo_fingerprint = None
                    vinfo_map_new = self._harness_reset()
                    if vinfo_map_new:
                        results = []
                        for c in range(self.n_cars):
                            obs, info = self._reset_car(
                                c, vinfo_map_new.get(self._entity_ids[c]))
                            results.append(
                                (obs, 0.0, True,
                                 {**info, 'terminal_reason': 'sim_frozen'}))
                        return results
            else:
                self._freeze_count = 0
            self._last_vinfo_fingerprint = fp

        # 5a. Multicar / realcar: precompute s_m for all cars
        # (needed for opponent obs + R_ps overtake reward)
        _mc_s_ms = None
        if (self._multicar or self._multighost_realcar_mode) and vinfo_map:
            _mc_s_ms = [0.0] * self.n_cars
            for cc in range(self.n_cars):
                if self._inactive[cc]:
                    continue
                vv = vinfo_map.get(self._entity_ids[cc])
                if vv:
                    pp, _ = self._geo.get_track_progress_sequential(
                        vv['x'], vv['y'], self._last_cl_idxs[cc])
                    _mc_s_ms[cc] = pp * self._geo.total_length

        # 5b. Compute obs/reward per car
        results = []
        for c in range(self.n_cars):
            if self._inactive[c]:
                results.append((self._default_obs(), 0.0, False,
                                self._inactive_info(c)))
                continue

            vinfo = vinfo_map.get(self._entity_ids[c])
            accel_raw = self._prev_accels[c] if self._steer_only else float(actions[c][1])
            applied_delta = float(self._prev_applied_deltas[c])
            applied_accel = float(self._prev_applied_accels[c])

            if not vinfo:
                results.append((self._default_obs(), 0.0, True,
                                {**self._default_info(),
                                 'terminal_reason': 'no_data'}))
                continue

            vinfo = self._sanitize_vinfo_velocity(c, vinfo)
            self._last_vinfos[c] = vinfo

            progress, self._last_cl_idxs[c] = \
                self._geo.get_track_progress_sequential(
                    vinfo['x'], vinfo['y'], self._last_cl_idxs[c])

            # Ghost obstacle: record ego trajectory + manage ghost state
            if (self._ghost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                pre_n = self._ghost.n_ghosts_sampled
                pre_prev = len(self._ghost.prev_lap_buffer)
                # ego lateral offset wrt centerline (Frenet D)
                ego_lat_offset = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
                self._ghost.update(
                    float(vinfo['x']), float(vinfo['y']),
                    ego_yaw_rad, float(progress), ego_lat_offset)
                # Periodic stats log (every 5000 step on inst 0)
                if (self._instance_slot == 0 and
                        self._total_step_count % 5000 == 0):
                    print(f'[Ghost inst=0 step={self._total_step_count}] '
                          f'{self._ghost.stats()}', flush=True)
                # Lap-complete signal
                if pre_prev != len(self._ghost.prev_lap_buffer):
                    print(f'[Ghost inst={self._instance_slot}] LAP_COMPLETE '
                          f'prev_lap_size={len(self._ghost.prev_lap_buffer)}',
                          flush=True)
                # Ghost sample signal
                if self._ghost.n_ghosts_sampled != pre_n:
                    print(f'[Ghost inst={self._instance_slot}] '
                          f'SAMPLED ghost @ prog={self._ghost.ghost_progress:.3f}',
                          flush=True)

            # Multi-ghost obstacle: record ego trajectory + advance + teleport check
            if (self._multighost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                ego_lat_offset = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
                pre_sampled = self._multighost.n_ghosts_sampled
                pre_pool = len(self._multighost.clean_lap_pool)
                pre_dirty = self._multighost.n_dirty_laps_dropped
                ego_speed = float(vinfo.get('vx', 0.0) or 0.0)
                self._multighost.update(
                    float(vinfo['x']), float(vinfo['y']),
                    ego_yaw_rad, float(progress), ego_lat_offset,
                    ego_speed_mps=ego_speed)
                if (self._instance_slot == 0 and
                        self._total_step_count % 5000 == 0):
                    print(f'[MultiGhost inst=0 step={self._total_step_count}] '
                          f'{self._multighost.stats()}', flush=True)
                if pre_pool != len(self._multighost.clean_lap_pool):
                    print(f'[MultiGhost inst={self._instance_slot}] CLEAN_LAP '
                          f'pool_size={len(self._multighost.clean_lap_pool)}',
                          flush=True)
                if pre_dirty != self._multighost.n_dirty_laps_dropped:
                    print(f'[MultiGhost inst={self._instance_slot}] DIRTY_LAP '
                          f'dropped={self._multighost.n_dirty_laps_dropped}',
                          flush=True)
                if (self._instance_slot == 0
                        and self._multighost.n_ghosts_sampled - pre_sampled > 0):
                    delta = self._multighost.n_ghosts_sampled - pre_sampled
                    print(f'[MultiGhost inst=0] +{delta} ghosts sampled '
                          f'(total {self._multighost.n_ghosts_sampled})',
                          flush=True)

            if self._frozen_obstacles[c]:
                obs, info = self._snapshot_car(c)
                info = dict(info)
                info['frozen_obstacle'] = True
                results.append((obs, 0.0, False, info))
                continue

            if self.n_cars == 1:
                self._step_counts[c] += 1

            speed_ms = math.sqrt(
                vinfo['vx']**2 + vinfo['vy']**2 + vinfo['vz']**2)
            speed_kmh = speed_ms * 3.6

            yaw_deg = vinfo.get('rot_z', 0.0)
            road_wheel_sdfs = self._geo.get_wheel_sdfs(
                vinfo['x'], vinfo['y'], yaw_deg)
            total_wheel_sdfs = self._geo.get_total_area_wheel_sdfs(
                vinfo['x'], vinfo['y'], yaw_deg)
            road_wheels_out = int(np.count_nonzero(road_wheel_sdfs <= 0.0))
            total_area_wheels_out = int(np.count_nonzero(total_wheel_sdfs <= 0.0))
            road_exit_for_penalty = road_wheels_out >= 2
            if not hasattr(self, '_road_exit_latches'):
                self._road_exit_latches = [False] * self.n_cars
            recovery_success = False
            if road_exit_for_penalty:
                self._road_exit_latches[c] = True
            elif (self._road_exit_latches[c]
                    and road_wheels_out <= self._recovery_success_wheels_out_threshold):
                recovery_success = True
                self._road_exit_latches[c] = False
            off_course = road_wheels_out >= 4
            track_sdf = float(np.max(road_wheel_sdfs))
            total_area_sdf = float(np.max(total_wheel_sdfs))
            center_track_sdf = self._geo.sdf_query(vinfo['x'], vinfo['y'])
            center_total_area_sdf = self._geo.total_area_sdf_query(
                vinfo['x'], vinfo['y'])
            hard_sdf = self._hard_oob_sdf_value(track_sdf, total_area_sdf)
            hard_out_of_bounds = hard_sdf <= self._hard_out_of_bounds_sdf
            collision_entries = collision_map.get(self._entity_ids[c], [])
            collision_details = self._build_collision_details(
                self._entity_ids[c], vinfo, collision_entries, vinfo_map)
            collision_with = [detail['with'] for detail in collision_details]
            car_collision = bool(collision_details)
            collision_event = False
            collision_rel_speed_kmh = None
            if car_collision:
                collision_signature = self._collision_signature(collision_details)
                self._register_recent_collision_targets(c, collision_details)
                if collision_signature != self._last_collision_signatures[c]:
                    collision_event = True
                    env_idx = self.env_start_idx + c
                    _is_learner_car = (
                        self._learner_car_idx < 0 or c == self._learner_car_idx)
                    if _is_learner_car:
                        detail_str = self._format_collision_log(collision_details)
                        print(
                            f'[Inst{self._instance_slot}] COLLISION {detail_str} '
                            f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                            f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                            f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                            flush=True,
                        )
                    self._last_collision_signatures[c] = collision_signature
                    hit_speeds = [
                        detail['rel_speed_kmh']
                        for detail in collision_details
                        if detail.get('rel_speed_kmh') is not None
                    ]
                    if hit_speeds:
                        collision_rel_speed_kmh = max(hit_speeds)
            else:
                self._last_collision_signatures[c] = ''

            fwd_speed = vinfo['vx']
            slip_angle = vinfo.get('slip_angle', 0.0)
            if slip_angle == 0.0 and abs(fwd_speed) > 1.0:
                slip_angle = math.atan2(vinfo['vy'], abs(fwd_speed))
            control_dt_s = self._last_control_dt_s()
            if hasattr(self._rewards[c], 'set_dt'):
                self._rewards[c].set_dt(control_dt_s)

            # Wall distance via swept SDF (path interpolation + 8-point bbox)
            px, py = self._prev_positions[c]
            min_wall = self._geo.get_wall_sdf_swept(
                px, py, vinfo['x'], vinfo['y'],
                vinfo.get('rot_z', 0.0))
            self._prev_positions[c] = (vinfo['x'], vinfo['y'])
            wall_contact = min_wall < self._rewards[c].WALL_CONTACT_DIST
            prev_off_cnt = self._off_track_counts[c]
            self._off_track_counts[c] = prev_off_cnt + 1 if off_course else 0
            if off_course and prev_off_cnt == 0:
                self._off_track_onset_counts_episode[c] += 1
            prev_wall_cnt = self._wall_contact_counts[c]
            self._wall_contact_counts[c] = prev_wall_cnt + 1 if wall_contact else 0
            if wall_contact and prev_wall_cnt == 0:
                self._wall_onset_counts_episode[c] += 1
            # Multi-ghost: mark in-progress lap dirty only when all four wheel
            # centers leave the road area. Road-edge/wall SDF proximity is
            # logged separately, but should not disqualify a valid racing lap.
            # Ghost collision dirty-marking happens inside multi_ghost.step_reward
            # (ghost obj knows its own collisions).
            if (self._multighost is not None
                    and (self._learner_car_idx < 0 or c == self._learner_car_idx)
                    and off_course):
                self._multighost.mark_lap_dirty()
            # Log wall-contact ONSET (first frame), ego only, regardless of
            # termination flag. Catches silent wall scraping that previously
            # only showed up as r_w penalty in the trace.
            if (wall_contact and prev_wall_cnt == 0 and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                print(
                    f'[Inst{self._instance_slot}] WALL_HIT sdf={min_wall:.2f} '
                    f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                    f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                    f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                    flush=True,
                )

            # Per-tyre slip data (from wheel template, None if unavailable)
            tyre_sa = None
            tyre_sr = None
            if all(k in vinfo for k in ('slip_angle_fl', 'slip_angle_fr', 'slip_angle_rl', 'slip_angle_rr')):
                tyre_sa = [vinfo['slip_angle_fl'], vinfo['slip_angle_fr'],
                           vinfo['slip_angle_rl'], vinfo['slip_angle_rr']]
                tyre_sr = [vinfo['slip_ratio_fl'], vinfo['slip_ratio_fr'],
                           vinfo['slip_ratio_rl'], vinfo['slip_ratio_rr']]

            if ((self._multicar or self._multighost_realcar_mode)
                    and _mc_s_ms is not None and self.n_cars > 1):
                opp_s = [_mc_s_ms[j] for j in range(self.n_cars) if j != c]
                opp_act = [not self._inactive[j]
                           for j in range(self.n_cars) if j != c]
                opp_idxs = [j for j in range(self.n_cars) if j != c]
                reward, reward_info = self._rewards[c].compute_multicar(
                    vinfo['x'], vinfo['y'], speed_kmh, progress,
                    is_off_course=off_course, slip_angle=slip_angle,
                    steer=self._actual_steers[c],
                    yaw_deg=vinfo.get('rot_z', 0.0),
                    min_wall=min_wall,
                    tyre_slip_angles=tyre_sa,
                    tyre_slip_ratios=tyre_sr,
                    ego_s_m=_mc_s_ms[c],
                    opp_s_ms=opp_s,
                    opp_active=opp_act,
                    opp_indices=opp_idxs,
                    track_length=self._geo.total_length,
                    collision_event=collision_event,
                    collision_rel_speed_kmh=collision_rel_speed_kmh)
                reward = self._apply_dirty_pass_filter(c, reward, reward_info)
            else:
                reward, reward_info = self._rewards[c].compute(
                    vinfo['x'], vinfo['y'], speed_kmh, progress,
                    is_off_course=off_course, slip_angle=slip_angle,
                    steer=self._actual_steers[c],
                    yaw_deg=vinfo.get('rot_z', 0.0),
                    min_wall=min_wall,
                    tyre_slip_angles=tyre_sa,
                    tyre_slip_ratios=tyre_sr)

            reward, reward_info, outside_total_area = self._apply_area_reward_shaping(
                c, reward, reward_info, road_exit_for_penalty, track_sdf, total_area_sdf,
                speed_ms)
            r_road_wall_margin = 0.0
            if self._reward_road_wall_margin_weight != 0.0:
                margin = max(0.0, float(self._road_wall_margin_m))
                depth = max(0.0, margin - float(min_wall))
                if depth > 0.0:
                    r_road_wall_margin = -self._reward_road_wall_margin_weight * depth
                    cap = max(0.0, float(self._reward_road_wall_margin_cap))
                    if cap > 0.0:
                        r_road_wall_margin = max(-cap, r_road_wall_margin)
                    reward += r_road_wall_margin
            if reward_info is not None:
                reward_info['r_road_wall_margin'] = float(r_road_wall_margin)
                reward_info['road_wall_sdf'] = float(min_wall)
            if (recovery_success
                    and self._reward_recovery_success_bonus != 0.0):
                bonus = float(self._reward_recovery_success_bonus)
                reward += bonus
                if reward_info is None:
                    reward_info = {}
                reward_info['r_recovery_success'] = bonus
                reward_info['recovery_success'] = 1
            elif reward_info is not None:
                reward_info.setdefault('r_recovery_success', 0.0)
                reward_info.setdefault('recovery_success', 0)
            self._last_track_sdfs[c] = float(track_sdf)
            self._last_total_area_sdfs[c] = float(total_area_sdf)

            # Ghost obstacle reward + info (learner car only)
            if (self._ghost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                ph_delta, ph_info = self._ghost.step_reward(
                    float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                    float(progress), float(speed_kmh),
                    self._ghost_w_collision,
                    self._ghost_w_collision_kmh,
                    self._ghost_w_passing)
                reward += ph_delta
                if reward_info is None:
                    reward_info = {}
                if ph_info:
                    reward_info.update({f'ghost_{k}' if not k.startswith('ghost_') else k: v
                                        for k, v in ph_info.items()})
                    # Physical brake-override: any frame with OBB overlap
                    # (re-)arms the brake countdown. We use ghost_overlap
                    # (every-frame) instead of ghost_collision (first-touch
                    # only) so that re-entering the same ghost's OBB after
                    # the brake expires triggers another brake event.
                    if (self._ghost_collision_brake_steps > 0
                            and ph_info.get('ghost_overlap', 0)):
                        self._ghost_brake_remaining[c] = (
                            self._ghost_collision_brake_steps)

            # Multi-ghost reward (slot-wise aggregation)
            if (self._multighost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                mg_delta, mg_info = self._multighost.step_reward(
                    float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                    float(progress), float(speed_kmh),
                    self._ghost_w_collision,
                    self._ghost_w_collision_kmh,
                    self._ghost_w_passing,
                    self._ghost_overlap_w_collision,
                    self._ghost_overlap_w_collision_kmh,
                    self._ghost_overlap_penalty_cap)
                reward += mg_delta
                if reward_info is None:
                    reward_info = {}
                if mg_info:
                    reward_info.update(mg_info)
                    # Mirror to legacy single-ghost keys so existing trace /
                    # monitor counters fire (they look for 'ghost_*' keys).
                    if mg_info.get('multighost_collision_count', 0) > 0:
                        reward_info['ghost_collision'] = (
                            reward_info.get('ghost_collision', 0)
                            + mg_info['multighost_collision_count'])
                        reward_info['ghost_collision_penalty'] = float(
                            mg_info.get('multighost_collision_penalty', 0.0))
                    if mg_info.get('multighost_pass_count', 0) > 0:
                        reward_info['ghost_pass'] = (
                            reward_info.get('ghost_pass', 0)
                            + mg_info['multighost_pass_count'])
                        reward_info['ghost_passing_reward'] = float(
                            mg_info.get('multighost_passing_reward', 0.0))
                        if self._seed_rolling_static_ghost_ahead_if_ready(
                                c, vinfo, reason='pass'):
                            reward_info['ghost_static_rolling_respawn'] = 1
                            reward_info['ghost_static_rolling_ahead_m'] = float(
                                self._ghost_static_rolling_min_ahead_m)
                    if mg_info.get('multighost_overlap_count', 0) > 0:
                        reward_info['ghost_overlap'] = 1
                    if mg_info.get('multighost_overlap_penalty', 0.0) > 0.0:
                        reward_info['ghost_overlap_penalty'] = float(
                            mg_info.get('multighost_overlap_penalty', 0.0))
                    if (self._ghost_collision_brake_steps > 0
                            and mg_info.get('multighost_overlap_count', 0) > 0):
                        self._ghost_brake_remaining[c] = (
                            self._ghost_collision_brake_steps)
                    if (self._ghost_static_rolling_enabled
                            and self._multighost_alive_count() <= 0
                            and self._seed_rolling_static_ghost_ahead_if_ready(
                                c, vinfo, reason='empty')):
                        reward_info['ghost_static_rolling_respawn'] = 1

            if reward_info:
                overtake_step = int(reward_info.get('overtake_step', 0))
                overtaken_step = int(reward_info.get('overtaken_step', 0))
                _is_learner_car = (
                    self._learner_car_idx < 0 or c == self._learner_car_idx)
                if (self._enable_overtake_logging and _is_learner_car and
                        (overtake_step > 0 or overtaken_step > 0)):
                    env_idx = self.env_start_idx + c
                    event = 'OVERTAKE' if overtake_step > 0 else 'OVERTAKEN'
                    if overtake_step > 0:
                        targets = reward_info.get("overtake_targets", []) or []
                    else:
                        targets = reward_info.get("overtaken_targets", []) or []
                    target_str = (','.join(f'Car{t}' for t in targets)
                                  if targets else '?')
                    print(
                        f'[Inst{self._instance_slot}] {event} target={target_str} '
                        f'rank={int(reward_info.get("rank", 1))} '
                        f'gap={float(reward_info.get("closest_gap_m", 0.0)):.1f}m '
                        f'ep_ot={int(reward_info.get("ep_overtakes", 0))} '
                        f'ep_loss={int(reward_info.get("ep_overtaken", 0))} '
                        f'prog={progress:.3f} spd={speed_kmh:.0f}km/h '
                        f'len={self._shared_step_count(c)}',
                        flush=True,
                    )
                dirty_pass_step = int(reward_info.get('dirty_pass_step', 0) or 0)
                if (self._enable_overtake_logging and _is_learner_car and
                        dirty_pass_step > 0):
                    dirty_targets = reward_info.get('dirty_pass_targets', []) or []
                    print(
                        f'[Inst{self._instance_slot}] DIRTY_PASS '
                        f'target={",".join(f"Car{t}" for t in dirty_targets)} '
                        f'removed_ps={-float(reward_info.get("r_dirty_pass", 0.0)):.1f} '
                        f'len={self._shared_step_count(c)}',
                        flush=True,
                    )

            terminated = False
            terminal_reason = ''

            # Accel spike backup (catches tunneling that SDF missed)
            accel_mag = math.sqrt(
                vinfo.get('accel_x', 0.0)**2 +
                vinfo.get('accel_y', 0.0)**2 +
                vinfo.get('accel_z', 0.0)**2)

            # Early termination: off-track/wall/impact ??park + respawn
            if car_collision and self._terminate_on_collision:
                terminated = True
                terminal_reason = 'collision'
                self._inactive[c] = True
            elif hard_out_of_bounds and self._terminate_on_hard_out_of_bounds:
                terminated = True
                terminal_reason = 'out_of_bounds'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] OUT_OF_BOUNDS '
                      f'{self._hard_out_of_bounds_source}_sdf={hard_sdf:.2f} '
                      f'road_sdf={track_sdf:.2f} total_sdf={total_area_sdf:.2f} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                      flush=True)
            elif off_course and self._terminate_on_off_track:
                terminated = True
                terminal_reason = 'off_track'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] OFF-TRACK sdf={min_wall:.2f} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                      flush=True)
            elif (self._off_track_jam_steps > 0 and
                  self._off_track_counts[c] > self._off_track_jam_steps):
                terminated = True
                terminal_reason = 'off_track_jam'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] OFFTRACK_JAM cnt={self._off_track_counts[c]} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                      flush=True)
            elif wall_contact and self._terminate_on_wall_contact:
                terminated = True
                terminal_reason = 'wall_contact'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] WALL sdf={min_wall:.2f} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                      flush=True)
            elif (self._wall_contact_jam_steps > 0 and
                  self._wall_contact_counts[c] > self._wall_contact_jam_steps):
                terminated = True
                terminal_reason = 'wall_contact_jam'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] WALL_JAM cnt={self._wall_contact_counts[c]} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                      flush=True)
            elif accel_mag > 150.0 and self._terminate_on_impact:
                terminated = True
                terminal_reason = 'impact'
                self._inactive[c] = True

                env_idx = self.env_start_idx + c
                print(f'[Inst{self._instance_slot}] IMPACT accel={accel_mag:.0f} '
                      f'spd={speed_kmh:.0f}km/h prog={progress:.3f} '
                      f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                      f'len={self._step_counts[c]} R={self._episode_rewards[c]:.0f}',
                      flush=True)

            # Speed-based stuck detection (all modes)
            if self._stuck_steps > 0 and self._stuck_speed_kmh > 0.0 and speed_kmh < self._stuck_speed_kmh:
                self._stuck_counts[c] += 1
                if self._stuck_counts[c] > self._stuck_steps:
                    terminated = True
                    terminal_reason = 'stuck_speed'
                    self._inactive[c] = True
    
                    env_idx = self.env_start_idx + c
                    print(f'[Inst{self._instance_slot}] STUCK spd={speed_kmh:.0f}km/h '
                          f'prog={progress:.3f} tot={self._rewards[c].total_progress:.3f} '
                          f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                          f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                          flush=True)
            else:
                self._stuck_counts[c] = 0

            # Position-based stuck detection (catches curb oscillation)
            self._pos_stuck_timers[c] += 1
            if self._pos_stuck_steps > 0 and self._pos_stuck_timers[c] >= self._pos_stuck_steps:
                ax, ay = self._pos_stuck_anchors[c]
                dist = math.sqrt((vinfo['x'] - ax)**2 + (vinfo['y'] - ay)**2)
                if dist < self._pos_stuck_dist and not terminated:
                    terminated = True
                    terminal_reason = 'stuck_pos'
                    self._inactive[c] = True
    
                    env_idx = self.env_start_idx + c
                    print(f'[Inst{self._instance_slot}] STUCK_POS dist={dist:.2f}m '
                          f'prog={progress:.3f} tot={self._rewards[c].total_progress:.3f} '
                          f'pos=({vinfo["x"]:.0f},{vinfo["y"]:.0f}) '
                          f'len={self._shared_step_count(c)} R={self._episode_rewards[c]:.0f}',
                          flush=True)
                self._pos_stuck_anchors[c] = (vinfo['x'], vinfo['y'])
                self._pos_stuck_timers[c] = 0

            # No progress safety net (cumulative meters - no wrap issues)
            if self._no_progress_steps > 0:
                current_m = self._rewards[c].total_progress_m
                distance_since_check = current_m - self._last_total_progress_ms[c]
                if distance_since_check >= self._no_progress_threshold_m:
                    self._no_progress_counts[c] = 0
                    self._last_total_progress_ms[c] = current_m
                else:
                    self._no_progress_counts[c] += 1
                    if self._no_progress_counts[c] > self._no_progress_steps:
                        self._inactive[c] = True
                        terminated = True
                        terminal_reason = 'stuck_noprog'

            truncated = False
            lap_limit_active = (
                self._lap_limit > 0.0 and
                (self._lap_limit_car_idx < 0 or c == self._lap_limit_car_idx)
            )
            if lap_limit_active and self._rewards[c].total_progress >= self._lap_limit:
                truncated = True
                if not terminated and self._rewards[c].FINISH_BONUS != 0.0:
                    reward += float(self._rewards[c].FINISH_BONUS)
                    reward_info['r_finish'] = reward_info.get('r_finish', 0.0) + float(
                        self._rewards[c].FINISH_BONUS
                    )
                if not terminated:
                    if abs(self._lap_limit - round(self._lap_limit)) < 1e-6:
                        terminal_reason = f'lap_limit_{int(round(self._lap_limit))}'
                    else:
                        terminal_reason = 'lap_limit'
            if not truncated and self._max_steps > 0 and self._shared_step_count(c) >= self._max_steps:
                truncated = True
                if not terminated:
                    terminal_reason = 'max_steps'

            if reward_info is None:
                reward_info = {}
            reward_info.setdefault('r_reset', 0.0)
            apply_reset_penalty = False
            if self.n_cars > 1:
                if terminal_reason in (
                        'out_of_bounds', 'off_track_jam', 'wall_contact',
                        'wall_contact_jam', 'impact'):
                    apply_reset_penalty = True
                elif (self._reset_penalty_on_stuck and terminal_reason in (
                        'stuck_speed', 'stuck_pos', 'stuck_noprog')):
                    apply_reset_penalty = True
            if apply_reset_penalty:
                reset_penalty = self._rewards[c].RESET_PENALTY
                reward -= reset_penalty
                reward_info['r_reset'] -= float(reset_penalty)

            static_stabilizing = False
            static_success = False
            static_pass_bonus = 0.0
            if self._static_task_enabled:
                is_static_learner = (c == self._learner_car_idx)
                if is_static_learner:
                    if self._static_stabilize_remaining > 0:
                        static_stabilizing = True
                        self._static_stabilize_remaining -= 1
                        terminated = False
                        truncated = False
                        terminal_reason = ''
                        self._inactive[c] = False
                        self._stuck_counts[c] = 0
                        self._off_track_counts[c] = 0
                        self._wall_contact_counts[c] = 0
                        self._pos_stuck_timers[c] = 0
                        self._no_progress_counts[c] = 0
                        reward = 0.0
                    else:
                        if self._rolling_static_task_enabled:
                            ego_total_m = float(self._rewards[c].total_progress_m)
                            obstacle_count = max(int(len(self._static_obstacle_target_total_ms)), 1)
                            for obs_car_idx, target_total_m in list(self._static_obstacle_target_total_ms.items()):
                                if ego_total_m - float(target_total_m) > self._static_pass_margin_m:
                                    self._static_pass_count += 1
                                    cycle_rank = ((self._static_pass_count - 1) % obstacle_count) + 1
                                    static_pass_bonus += float(cycle_rank)
                                    self._static_last_passed_obstacle_id = int(obs_car_idx)
                                    self._static_passed_ids.append(int(obs_car_idx))
                                    if len(self._static_passed_ids) > 32:
                                        self._static_passed_ids = self._static_passed_ids[-32:]
                                    self._respawn_rolling_static_obstacle(int(obs_car_idx), ego_total_m)
                        else:
                            ego_s_abs = float(progress) * self._geo.total_length
                            for obs_car_idx, obs_s_abs in self._static_obstacle_progress_m.items():
                                if self._static_passed.get(obs_car_idx, False):
                                    continue
                                delta = ((ego_s_abs - obs_s_abs + 0.5 * self._geo.total_length)
                                         % self._geo.total_length) - 0.5 * self._geo.total_length
                                if delta > self._static_pass_margin_m:
                                    self._static_passed[obs_car_idx] = True
                                    self._static_last_passed_obstacle_id = int(obs_car_idx)
                                    self._static_passed_ids.append(int(obs_car_idx))
                                    self._static_pass_count += 1
                                    static_pass_bonus += float(self._static_pass_count)
                        if static_pass_bonus > 0.0:
                            reward += static_pass_bonus
                        if terminal_reason == 'max_steps':
                            terminal_reason = 'static_timeout'
                        if (self._rolling_static_task_enabled and
                                terminal_reason.startswith('lap_limit')):
                            static_success = True
                        if ((not self._rolling_static_task_enabled) and
                                self._static_pass_count >= len(self._static_obstacle_progress_m)):
                            truncated = True
                            terminal_reason = 'static_success_6of6'
                            static_success = True
                else:
                    terminated = False
                    truncated = False
                    terminal_reason = ''
                    self._inactive[c] = False
                    self._stuck_counts[c] = 0
                    self._off_track_counts[c] = 0
                    self._wall_contact_counts[c] = 0
                    self._pos_stuck_timers[c] = 0
                    self._no_progress_counts[c] = 0
                    reward = 0.0
                reward_info['r_static_pass'] = float(static_pass_bonus)
                reward_info['static_pass_count'] = int(self._static_pass_count)

            interaction_info = self._update_interaction_events(
                c,
                vinfo_map,
                float(_mc_s_ms[c]) if self._multicar and _mc_s_ms is not None else 0.0,
                collision_event=collision_event,
                off_course=off_course,
                wall_contact=wall_contact,
                terminated=terminated or truncated,
            )
            reward += float(interaction_info['dynamic_pass_bonus'])
            reward += float(interaction_info['frozen_bypass_bonus'])
            reward_info['r_pass_dynamic'] = float(interaction_info['dynamic_pass_bonus'])
            reward_info['r_bypass_frozen'] = float(interaction_info['frozen_bypass_bonus'])
            reward_info['dynamic_pass_step'] = int(interaction_info['dynamic_pass_step'])
            reward_info['frozen_bypass_step'] = int(interaction_info['frozen_bypass_step'])
            reward_info['ep_dynamic_passes'] = int(self._episode_dynamic_passes[c])
            reward_info['ep_frozen_bypasses'] = int(self._episode_frozen_bypasses[c])

            if self._multicar and _mc_s_ms is not None:
                opp_vinfos = [
                    vinfo_map.get(self._entity_ids[j])
                    if not self._inactive[j] else None
                    for j in range(self.n_cars) if j != c
                ]
                opp_s_obs = [_mc_s_ms[j] for j in range(self.n_cars) if j != c]
                obs = self._build_multicar_obs(
                    c, vinfo, progress, off_course, wall_contact,
                    opponent_vinfos=opp_vinfos,
                    opp_s_ms=opp_s_obs,
                    ego_s_m=_mc_s_ms[c],
                    car_contact=car_collision,
                )
            else:
                obs = self._build_base_obs(
                    c,
                    vinfo, progress, self._shared_step_count(c), self._max_steps,
                    self._prev_steers[c], self._prev_accels[c],
                    is_off_course=off_course, is_wall_contact=wall_contact)

            # Ghost obstacle: append 8-dim ghost obs (Frenet + ego frame)
            if (self._ghost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
                ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
                ph_obs = self._ghost.get_obs(
                    float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                    float(progress), ego_lat, ego_v_fwd)
                obs = np.concatenate([obs, np.array(ph_obs, dtype=np.float32)])

            # Multi-ghost: append 14횞9 = 126-dim sorted slot obs (with optional
            # domain-randomization mask for vision-transition robustness).
            if self._multighost_realcar_mode:
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                mg_obs = self._build_realcar_ghost_obs_for_car(
                    c, vinfo, progress, ego_yaw_rad)
                if self._multighost_dim_mask_prob > 0.0:
                    mg_obs = apply_multighost_obs_dim_mask(
                        mg_obs, self._multighost_dim_mask_prob)
                mg_obs = self._select_multighost_obs_for_policy(mg_obs)
                obs = np.concatenate([obs, mg_obs.astype(np.float32)])
            elif (self._multighost is not None and
                    (self._learner_car_idx < 0 or c == self._learner_car_idx)):
                ego_yaw_rad = math.radians(vinfo.get('rot_z', 0.0))
                ego_lat = self._geo.get_signed_lateral_offset(float(vinfo['x']), float(vinfo['y']))
                ego_v_fwd = float(vinfo.get('vx', 0.0) or 0.0)
                ego_v_lat = float(vinfo.get('vy', 0.0) or 0.0)
                tdx, tdy = self._geo.get_track_direction(
                    float(vinfo['x']), float(vinfo['y']))
                ego_tangent = math.atan2(tdy, tdx)
                mg_obs = self._multighost.get_obs(
                    float(vinfo['x']), float(vinfo['y']), ego_yaw_rad,
                    float(progress), ego_lat, ego_v_fwd, ego_v_lat,
                    ego_track_tangent_rad=ego_tangent)
                if self._multighost_dim_mask_prob > 0.0:
                    mg_obs = apply_multighost_obs_dim_mask(
                        mg_obs, self._multighost_dim_mask_prob)
                mg_obs = self._select_multighost_obs_for_policy(mg_obs)
                obs = np.concatenate([obs, mg_obs.astype(np.float32)])
            obs = self._append_slip_estimator_obs(c, obs, vinfo)
            self._maybe_log_slip_dataset(c, vinfo)

            self._prev_steers[c] = self._actual_steers[c]
            self._prev_accels[c] = applied_accel
            self._steer_delta_histories[c] = (
                [float(np.clip(applied_delta, -1.0, 1.0))] +
                self._steer_delta_histories[c][:2]
            )
            self._accel_histories[c] = (
                [float(np.clip(applied_accel, -1.0, 1.0))] +
                self._accel_histories[c][:2]
            )
            self._last_progresses[c] = progress
            self._episode_rewards[c] += reward
            if self.n_cars == 1:
                self._episode_lengths[c] += 1

            info = self._make_info(
                c, vinfo, progress, reward_info, min_wall,
                collision=car_collision, collision_with=collision_with,
                collision_details=collision_details,
                track_sdf=track_sdf,
                total_area_sdf=total_area_sdf,
                center_track_sdf=center_track_sdf,
                center_total_area_sdf=center_total_area_sdf,
                road_wheels_out=road_wheels_out,
                total_area_wheels_out=total_area_wheels_out,
                outside_total_area=outside_total_area,
                off_track=off_course)
            info['frozen_obstacle'] = bool(self._frozen_obstacles[c])
            info['reward_info'] = reward_info
            if self._static_task_enabled:
                info['static_task_mode'] = self._task_mode
                info['static_layout_seed'] = int(self._static_layout_seed or 0)
                info['static_pass_count'] = int(self._static_pass_count)
                info['static_passed_obstacle_ids'] = list(self._static_passed_ids)
                info['static_last_passed_obstacle_id'] = int(self._static_last_passed_obstacle_id)
                info['static_stabilizing'] = bool(static_stabilizing)
                info['static_success'] = bool(static_success)
                info['static_failed_obstacle_id'] = int(self._static_failed_obstacle_id)
                if c == self._learner_car_idx and self._static_layout is not None:
                    info['static_layout'] = self._static_layout
            done = terminated or truncated
            if done and self._should_freeze_opponent_on_done(c, terminal_reason):
                self._frozen_obstacles[c] = True
                self._inactive[c] = False
                info['frozen_obstacle'] = True
            if done:
                info['episode'] = {
                    'r': self._episode_rewards[c],
                    'l': self._shared_episode_length(c),
                }
                info['terminal_reason'] = terminal_reason
                info['terminal_observation'] = obs

            results.append((obs, float(reward), done, info))

        done_indices = [i for i, (_, _, done, _) in enumerate(results) if done]
        scenario_reset_reason = ''
        if done_indices:
            if self._scenario_reset_on_any_done:
                scenario_reset_reason = (
                    results[done_indices[0]][3].get('terminal_reason', '')
                    or 'scenario_reset'
                )
            else:
                learner_done_reason = ''
                if self._learner_car_idx >= 0 and self._learner_car_idx in done_indices:
                    learner_done_reason = (
                        results[self._learner_car_idx][3].get('terminal_reason', '')
                        or 'learner_done'
                    )
                lap_limit_reason = next(
                    (
                        results[i][3].get('terminal_reason', '')
                        for i in done_indices
                        if results[i][3].get('terminal_reason', '').startswith('lap_limit')
                    ),
                    '',
                )
                learner_soft_reset_all = (
                    bool(learner_done_reason)
                    and (
                        self._teleport_reset_all_on_learner_done
                        or (
                            self._task_mode in (
                                'static_obstacle_pass',
                                'rolling_static_obstacle_pass',
                            )
                            and self._teleport_reset_on_done
                        )
                    )
                )
                if learner_done_reason and not learner_soft_reset_all:
                    scenario_reset_reason = learner_done_reason
                elif lap_limit_reason:
                    scenario_reset_reason = lap_limit_reason
                else:
                    alive_cars = sum(0 if inactive else 1 for inactive in self._inactive)
                    if (self._scenario_reset_alive_threshold > 0 and
                            alive_cars <= self._scenario_reset_alive_threshold):
                        scenario_reset_reason = (
                            f'alive_threshold_{self._scenario_reset_alive_threshold}'
                        )

        if scenario_reset_reason:
            for c in range(self.n_cars):
                self._inactive[c] = True
                obs_c, reward_c, done_c, info_c = results[c]
                info_c = dict(info_c)
                info_c['scenario_reset_request'] = True
                if c not in done_indices:
                    info_c['episode'] = {
                        'r': self._episode_rewards[c],
                        'l': self._shared_episode_length(c),
                    }
                    info_c['terminal_reason'] = scenario_reset_reason
                    info_c['terminal_observation'] = obs_c
                    done_c = True
                results[c] = (obs_c, float(reward_c), done_c, info_c)

        # Realcar mode: chase respawn - keep dropped-out NPCs in ego's window
        if (self._multighost_realcar_mode
                and self.n_cars > 1
                and not scenario_reset_reason):
            self._maybe_teleport_far_npcs(_mc_s_ms)

        if all(self._inactive) and self.n_cars > 1 and self._teleport_reset_on_done:
            # All cars stuck - soft reset via teleport (not hard reset)
            print(f'[Inst{self._instance_slot}] ALL CARS STUCK, soft reset (teleport)...',
                  flush=True)
            try:
                all_cars = list(range(self.n_cars))
                prior_results = list(results)
                reset_result = self.respawn_done_cars(all_cars)
                if reset_result is not None:
                    for c in all_cars:
                        if c in reset_result:
                            reset_obs, reset_info = reset_result[c]
                            prev_obs, prev_reward, prev_done, prev_info = prior_results[c]
                            merged_info = dict(reset_info)
                            merged_info['reset_reason'] = 'all_stuck_soft'
                            merged_info['reset_via'] = merged_info.get('reset_via', 'teleport')
                            if prev_done:
                                # Preserve the true terminal transition so replay, episode
                                # stats, and secondary selection reflect the learner outcome
                                # instead of the follow-up soft reset bookkeeping.
                                if 'episode' in prev_info:
                                    merged_info['episode'] = prev_info['episode']
                                merged_info['terminal_reason'] = (
                                    prev_info.get('terminal_reason', '') or 'all_stuck_soft'
                                )
                                merged_info['terminal_observation'] = prev_info.get(
                                    'terminal_observation', prev_obs)
                                if 'reward_info' in prev_info:
                                    merged_info['reward_info'] = prev_info['reward_info']
                                for key in (
                                        'static_task_mode',
                                        'static_layout_seed',
                                        'static_layout',
                                        'static_pass_count',
                                        'static_passed_obstacle_ids',
                                        'static_stabilizing',
                                        'static_success',
                                        'static_failed_obstacle_id',
                                        'wall_contact_count_per_episode',
                                        'off_track_count_per_episode',
                                        'terminal_wall_sdf',
                                        'ego_x',
                                        'ego_y'):
                                    if key in prev_info:
                                        merged_info[key] = prev_info[key]
                                results[c] = (reset_obs, float(prev_reward), True, merged_info)
                            else:
                                merged_info['terminal_reason'] = 'all_stuck_soft'
                                results[c] = (reset_obs, 0.0, True, merged_info)
                    print(f'[Inst{self._instance_slot}] soft reset done.', flush=True)
                else:
                    raise RuntimeError('soft reset failed')
            except Exception as e:
                # Fallback to hard reset
                import threading
                print(f'[Inst{self._instance_slot}] soft reset failed ({e}), hard reset...',
                      flush=True)
                self._resetting = True
                self._reset_thread = threading.Thread(
                    target=self._do_async_reset, daemon=True)
                self._reset_thread.start()

        return results

    def _do_async_reset(self):
        """Background harness reset - only talks to harness_server.

        Does NOT touch _fstep or _connected (avoids race condition).
        Sets _reset_ready flag for main thread to reconnect.
        """
        try:
            self._freeze_count = 0
            self._last_vinfo_fingerprint = None
            # Only send reset command to harness_server (stop/load/start)
            # Don't touch _fstep here - main thread will reconnect
            if self._connected:
                try:
                    self._fstep.close()
                except Exception:
                    pass
                self._connected = False
            self._harness.reset_instance(self.instance_id)
            import time
            time.sleep(0.5)
            # Signal main thread to reconnect + reset cars
            self._reset_ready = True
            print(f'[Inst{self._instance_slot}] async reset done.',
                  flush=True)
        except Exception as e:
            print(f'[Inst{self._instance_slot}] async reset error: {e}',
                  flush=True)
            self._reset_ready = True  # still let main thread try to recover

    def _make_info(self, c, vinfo, progress, reward_info=None, min_wall=20.0,
                   collision=False, collision_with=None, collision_details=None,
                   track_sdf=0.0, total_area_sdf=0.0,
                   center_track_sdf=0.0, center_total_area_sdf=0.0,
                   road_wheels_out=0, total_area_wheels_out=0,
                   outside_total_area=False, off_track=False):
        speed_ms = math.sqrt(
            vinfo['vx']**2 + vinfo['vy']**2 + vinfo['vz']**2)
        ri = reward_info or {}
        vx = vinfo.get('vx', 0.0)
        vy = vinfo.get('vy', 0.0)
        yaw_deg = vinfo.get('rot_z', 0.0)
        signed_offset = self._geo.get_signed_lateral_offset(vinfo['x'], vinfo['y'])
        heading_err = self._geo.get_heading_error(vinfo['x'], vinfo['y'], yaw_deg)
        collision_with = list(collision_with or [])
        collision_details = list(collision_details or [])
        collision_primary = collision_details[0] if collision_details else {}
        camera_frame = self._latest_camera_frames[c] if c < len(self._latest_camera_frames) else None
        return {
            'speed_kmh': speed_ms * 3.6,
            'progress': progress,
            'total_progress': self._rewards[c].total_progress,
            'spawn_progress': self._spawn_progresses[c],
            'episode_step_shared': int(self._shared_episode_length(c)),
            'frozen_obstacle': bool(self._frozen_obstacles[c]),
            'ego_x': vinfo['x'],
            'ego_y': vinfo['y'],
            'yaw_deg': yaw_deg,
            'lap_count': self._rewards[c].lap_count,
            'last_lap_time': self._rewards[c].last_lap_time,
            'collision': collision,
            'collision_with': collision_with,
            'collision_details': collision_details,
            'collision_side': collision_primary.get('side', ''),
            'collision_rel_speed_kmh': collision_primary.get('rel_speed_kmh'),
            'collision_object_type': collision_primary.get('object_type', -1),
            'collision_point': collision_primary.get('point'),
            'track_sdf': track_sdf,
            'total_area_sdf': total_area_sdf,
            'center_track_sdf': center_track_sdf,
            'center_total_area_sdf': center_total_area_sdf,
            'road_wheels_out': int(road_wheels_out),
            'total_area_wheels_out': int(total_area_wheels_out),
            'outside_total_area': outside_total_area,
            'off_track': off_track,
            'rank': int(ri.get('rank', 1)),
            'closest_gap_m': float(ri.get('closest_gap_m', self._geo.total_length)),
            'closest_ahead_gap_m': float(ri.get('closest_ahead_gap_m', self._geo.total_length)),
            'closest_behind_gap_m': float(ri.get('closest_behind_gap_m', self._geo.total_length)),
            'overtake_step': int(ri.get('overtake_step', 0)),
            'overtaken_step': int(ri.get('overtaken_step', 0)),
            'ep_overtakes': int(ri.get('ep_overtakes', 0)),
            'ep_overtaken': int(ri.get('ep_overtaken', 0)),
            'ep_collisions': int(ri.get('ep_collisions', 0)),
            'dynamic_pass_step': int(ri.get('dynamic_pass_step', 0)),
            'frozen_bypass_step': int(ri.get('frozen_bypass_step', 0)),
            'ep_dynamic_passes': int(ri.get('ep_dynamic_passes', 0)),
            'ep_frozen_bypasses': int(ri.get('ep_frozen_bypasses', 0)),
            'ep_min_gap_m': float(ri.get('ep_min_gap_m', self._geo.total_length)),
            'terminal_reason': '',
            # Telemetry fields for LapProfiler
            'accel_x': vinfo.get('accel_x', 0.0),
            'accel_y': vinfo.get('accel_y', 0.0),
            'vx': vx,
            'vy': vy,
            'yaw_rate': vinfo.get('ang_vz', 0.0),
            'sim_steer': self._actual_steers[c],
            'control_dt_s': self._last_control_dt_s(),
            'control_fstep_count': int(self._last_fstep_count),
            'raw_action_delay_ticks': int(self._last_raw_action_delay_ticks[c]),
            'action_stale_ticks': int(self._last_action_stale_ticks[c]),
            'action_age_ticks': int(self._last_action_age_ticks[c]),
            'action_ready_missed': int(self._last_action_ready_missed[c]),
            'used_fallback_action': int(self._last_used_fallback_action[c]),
            'policy_action_delay_steps': int(
                self._last_policy_action_delay_steps[c]),
            'policy_action_age_steps': int(
                self._last_policy_action_age_steps[c]),
            'policy_action_ready_missed': int(
                self._last_policy_action_ready_missed[c]),
            'policy_action_used_fallback': int(
                self._last_policy_action_used_fallback[c]),
            'policy_action_dropped_stale': int(
                self._last_policy_action_dropped_stale[c]),
            'control_steer_delta_norm': float(self._prev_applied_deltas[c]),
            'control_accel_norm': float(self._prev_applied_accels[c]),
            'throttle': vinfo.get('throttle', 0.0),
            'brake': vinfo.get('brake', 0.0),
            'front_slip_abs': 0.5 * (abs(vinfo.get('slip_angle_fl', 0.0)) +
                                     abs(vinfo.get('slip_angle_fr', 0.0))),
            'rear_slip_abs': 0.5 * (abs(vinfo.get('slip_angle_rl', 0.0)) +
                                    abs(vinfo.get('slip_angle_rr', 0.0))),
            'rear_slip_ratio_max': max(abs(vinfo.get('slip_ratio_rl', 0.0)),
                                       abs(vinfo.get('slip_ratio_rr', 0.0))),
            'min_wall_dist': ri.get('min_wall_dist', min_wall),
            'terminal_wall_sdf': float(min_wall),
            'is_off_course': ri.get('is_off_course', False),
            'wall_contact': min_wall < self._rewards[c].WALL_CONTACT_DIST,
            'wall_contact_count_per_episode': int(self._wall_onset_counts_episode[c]),
            'off_track_count_per_episode': int(self._off_track_onset_counts_episode[c]),
            'beta': math.atan2(vy, max(abs(vx), 0.01)),
            'signed_offset': signed_offset,
            'heading_err': heading_err,
            'camera_available': camera_frame is not None,
            'camera_port': self._camera_ports[c] if c < len(self._camera_ports) else None,
            'camera_packet_id': None if camera_frame is None else camera_frame.packet_id,
            'camera_shape': None if camera_frame is None else tuple(camera_frame.image_rgb.shape),
            'camera_age_sec': None if camera_frame is None else max(0.0, time.time() - camera_frame.received_at),
            # Ghost obstacle (only learner car gets non-empty values)
            'ghost_x': float(self._ghost.ghost_x) if (
                self._ghost is not None and self._ghost.ghost_x is not None
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
            ) else 0.0,
            'ghost_y': float(self._ghost.ghost_y) if (
                self._ghost is not None and self._ghost.ghost_y is not None
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
            ) else 0.0,
            'ghost_yaw': float(self._ghost.ghost_yaw) if (
                self._ghost is not None and self._ghost.ghost_yaw is not None
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
            ) else 0.0,
            'ghost_active': bool(
                self._ghost is not None and self._ghost.ghost_x is not None
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
            ),
            'ghost_dist_m': float(ri.get('ghost_dist', 0.0)) if isinstance(ri, dict) else 0.0,
            'ghost_speed_kmh': float(self._ghost.ghost_velocity_mps * 3.6) if (
                self._ghost is not None and self._ghost.ghost_velocity_mps is not None
                and (self._learner_car_idx < 0 or c == self._learner_car_idx)
            ) else 0.0,
            'ghost_n_passes': int(self._ghost.n_ghost_passes) if self._ghost else 0,
            'ghost_n_collisions': int(self._ghost.n_ghost_collisions) if self._ghost else 0,
            'ghost_car_length_m': float(self._ghost_car_length_m) if self._ghost else 0.0,
            'ghost_car_width_m': float(self._ghost_car_width_m) if self._ghost else 0.0,
            # Multi-ghost: per-slot positions for monitor (up to 14). Empty slots
            # are omitted. Also populates the legacy ghost_x/y/yaw above with the
            # nearest-ahead ghost so the existing single-ghost monitor renders
            # SOMETHING immediately. Proper multi-ghost rendering uses
            # multighost_slots below.
            **self._multighost_info_block(c, vinfo),
            **self._ghost_prev_lap_snapshot(c),
        }

    def _maybe_log_slip_dataset(self, c, vinfo):
        """Dump per-step (features, sim per-tire targets) for offline learned-
        estimator training. Independent of slip_estimator_enabled."""
        if not self._slip_dataset_collect:
            return
        from morai_rl.features import _tyre_estimator
        vx = float(vinfo.get('vx', 0.0) or 0.0)
        vy = float(vinfo.get('vy', 0.0) or 0.0)
        yaw_rate_rad = math.radians(float(vinfo.get('ang_vz', 0.0) or 0.0))
        ax = float(vinfo.get('accel_x', 0.0) or 0.0)
        ay = float(vinfo.get('accel_y', 0.0) or 0.0)
        tyre_loads = _tyre_estimator.estimate(ax, ay)
        body_slip = math.atan2(vy, vx) if abs(vx) > 1.0 else 0.0
        prev_a = float(self._prev_accels[c] or 0.0)
        features = [
            vx, vy, float(vinfo.get('vz', 0.0) or 0.0),
            ax, ay, float(vinfo.get('accel_z', 0.0) or 0.0),
            yaw_rate_rad,
            math.radians(float(vinfo.get('ang_vx', 0.0) or 0.0)),
            math.radians(float(vinfo.get('ang_vy', 0.0) or 0.0)),
            float(self._actual_steers[c] or 0.0),
            prev_a if prev_a > 0 else 0.0,        # throttle
            -prev_a if prev_a < 0 else 0.0,       # brake
            body_slip,
            float(tyre_loads[0]), float(tyre_loads[1]),
            float(tyre_loads[2]), float(tyre_loads[3]),
        ]
        sim_sa = [
            float(vinfo.get('slip_angle_fl', 0.0) or 0.0),
            float(vinfo.get('slip_angle_fr', 0.0) or 0.0),
            float(vinfo.get('slip_angle_rl', 0.0) or 0.0),
            float(vinfo.get('slip_angle_rr', 0.0) or 0.0),
        ]
        sim_sr = [
            float(vinfo.get('slip_ratio_fl', 0.0) or 0.0),
            float(vinfo.get('slip_ratio_fr', 0.0) or 0.0),
            float(vinfo.get('slip_ratio_rl', 0.0) or 0.0),
            float(vinfo.get('slip_ratio_rr', 0.0) or 0.0),
        ]
        import json as _json
        try:
            with open('/tmp/slip_dataset.jsonl', 'a') as _f:
                _f.write(_json.dumps(
                    {'f': features, 'sa': sim_sa, 'sr': sim_sr}) + '\n')
        except Exception:
            pass

    def _append_slip_estimator_obs(self, c, obs, vinfo):
        """Append 8 estimated per-tire dims (slip_angle FL/FR/RL/RR + slip_ratio FL/FR/RL/RR).

        Inputs come from base Vehicle Info fields, so this runs identically at
        deploy time (vy/vx via local_velocity, yaw_rate via ang_vz, ax via
        local_acceleration). The actor consumes these dims via the agent-side
        _actor_obs swap; the critic continues to see the sim per-tire values
        already present at idx 14..21 of the base obs.
        """
        if not self._slip_estimator_enabled:
            return obs
        from morai_rl.features import _tyre_estimator
        from morai_rl.slip_estimator import estimate_per_tire_8

        vx = float(vinfo.get('vx', 0.0) or 0.0)
        vy = float(vinfo.get('vy', 0.0) or 0.0)
        yaw_rate_rad = math.radians(float(vinfo.get('ang_vz', 0.0) or 0.0))
        # Use sim's reported physical steer angle (radians) directly. This is
        # part of base Vehicle Info (field 20) so it's deploy-portable.
        steer_rad = float(vinfo.get('steer_angle', 0.0) or 0.0)
        ax = float(vinfo.get('accel_x', 0.0) or 0.0)
        ay = float(vinfo.get('accel_y', 0.0) or 0.0)
        tyre_loads = _tyre_estimator.estimate(ax, ay)
        est = estimate_per_tire_8(
            vx, vy, yaw_rate_rad, steer_rad, ax, tyre_loads)
        return np.concatenate([obs, np.array(est, dtype=np.float32)])

    def _multighost_info_block(self, c, vinfo):
        """Per-step info dict augmentation for multi-ghost monitor display.

        Returns:
          - multighost_slots: list of {x, y, yaw, speed_kmh, slot_idx} for each
            currently-alive ghost slot (up to n_active). Empty when no
            multi-ghost or learner_car mismatch.
          - ghost_x/y/yaw/active: OVERRIDES the single-ghost values when
            multi-ghost is active, picking the closest-ahead alive slot. This
            lets the existing single-ghost monitor JS render at least one
            ghost without code changes.
        """
        if self._multighost is None:
            return {'multighost_slots': []}
        if not (self._learner_car_idx < 0 or c == self._learner_car_idx):
            return {'multighost_slots': []}
        slots_out = []
        nearest_ahead = None
        nearest_ahead_dist = float('inf')
        ego_x = float(vinfo.get('x', 0.0)) if vinfo else 0.0
        ego_y = float(vinfo.get('y', 0.0)) if vinfo else 0.0
        for i, slot in enumerate(self._multighost.slots):
            if not slot.active or slot.ghost_x is None:
                continue
            entry = {
                'slot_idx': i,
                'x': float(slot.ghost_x),
                'y': float(slot.ghost_y),
                'yaw': float(slot.ghost_yaw or 0.0),
                'speed_kmh': float((slot.ghost_velocity_mps or 0.0) * 3.6),
            }
            slots_out.append(entry)
            d = (slot.ghost_x - ego_x) ** 2 + (slot.ghost_y - ego_y) ** 2
            if d < nearest_ahead_dist:
                nearest_ahead_dist = d
                nearest_ahead = entry
        out = {'multighost_slots': slots_out}
        # Override single-ghost fields with the nearest alive multi-ghost slot,
        # so the existing monitor JS (which only knows car.ghost_x/y/yaw) draws
        # at least one ghost. Once monitor learns multighost_slots[], this hack
        # can be removed.
        if nearest_ahead is not None:
            out['ghost_x'] = nearest_ahead['x']
            out['ghost_y'] = nearest_ahead['y']
            out['ghost_yaw'] = nearest_ahead['yaw']
            out['ghost_active'] = True
            out['ghost_speed_kmh'] = nearest_ahead['speed_kmh']
            out['ghost_car_length_m'] = float(self._ghost_car_length_m)
            out['ghost_car_width_m'] = float(self._ghost_car_width_m)
            out['ghost_dist_m'] = float(math.sqrt(nearest_ahead_dist))
        # Always emit cumulative pass / collision counts (legacy field names so
        # monitor + trace pick them up without further code changes).
        out['ghost_n_passes'] = int(self._multighost.n_ghost_passes)
        out['ghost_n_collisions'] = int(self._multighost.n_ghost_collisions)
        # Per-episode matchup info - n_active = how many slots ENABLED for this
        # episode (1vN matchup count); n_alive = how many actually have a ghost
        # spawned right now (??n_active when pool is small or in cooldown).
        out['multighost_n_active'] = int(self._multighost.n_active)
        out['multighost_n_alive'] = int(sum(
            1 for s in self._multighost.slots if s.active and s.ghost_x is not None))
        # Lap pool counters (for monitor display)
        out['multighost_clean_pool_size'] = int(len(self._multighost.clean_lap_pool))
        out['multighost_dirty_dropped'] = int(self._multighost.n_dirty_laps_dropped)
        out['multighost_clean_committed'] = int(self._multighost.n_clean_laps_committed)
        try:
            from morai_rl import ghost as _ghost_mod
            out['multighost_global_pool_size'] = int(len(_ghost_mod._global_lap_pool))
        except Exception:
            out['multighost_global_pool_size'] = 0
        return out

    def _ghost_prev_lap_snapshot(self, c):
        """Sub-sample prev_lap_buffer to ~50 points, but only emit on the
        single step when a lap was just committed (avoids per-step trace bloat)."""
        ph = self._ghost
        if ph is None or not (self._learner_car_idx < 0 or c == self._learner_car_idx):
            return {'ghost_prev_lap_xs': [], 'ghost_prev_lap_ys': []}
        if not ph.lap_just_completed or not ph.prev_lap_buffer:
            return {'ghost_prev_lap_xs': [], 'ghost_prev_lap_ys': []}
        buf = ph.prev_lap_buffer
        target_n = 50
        if len(buf) > target_n:
            stride = max(1, len(buf) // target_n)
            sub = buf[::stride]
        else:
            sub = buf
        ph.lap_just_completed = False
        return {
            'ghost_prev_lap_xs': [float(p[0]) for p in sub],
            'ghost_prev_lap_ys': [float(p[1]) for p in sub],
        }

    def _inactive_info(self, c):
        """Return info for an inactive car while preserving its last position."""
        info = {
            **self._default_info(),
            'inactive': True,
            'terminal_reason': '',
            'progress': self._last_progresses[c],
            'total_progress': self._rewards[c].total_progress,
            'spawn_progress': self._spawn_progresses[c],
            'dynamic_pass_step': 0,
            'frozen_bypass_step': 0,
            'ep_dynamic_passes': int(self._episode_dynamic_passes[c]),
            'ep_frozen_bypasses': int(self._episode_frozen_bypasses[c]),
        }
        last_v = self._last_vinfos[c]
        if last_v is None:
            return info

        speed_ms = math.sqrt(
            last_v['vx']**2 + last_v['vy']**2 + last_v['vz']**2)
        info.update({
            'speed_kmh': speed_ms * 3.6,
            'ego_x': last_v['x'],
            'ego_y': last_v['y'],
            'yaw_deg': last_v.get('rot_z', 0.0),
            'lap_count': self._rewards[c].lap_count,
            'last_lap_time': self._rewards[c].last_lap_time,
            'collision': False,
            'collision_with': [],
            'collision_details': [],
            'collision_side': '',
            'collision_rel_speed_kmh': None,
            'collision_object_type': -1,
            'collision_point': None,
            'track_sdf': 0.0,
            'off_track': False,
        })
        return info

    def _default_obs(self):
        return np.zeros(self._obs_dim, dtype=np.float32)

    def _default_info(self):
        return {
            'speed_kmh': 0.0,
            'progress': 0.0,
            'yaw_deg': 0.0,
            'collision': False,
            'collision_with': [],
            'collision_details': [],
            'collision_side': '',
            'collision_rel_speed_kmh': None,
            'collision_object_type': -1,
            'collision_point': None,
            'track_sdf': 0.0,
            'sim_steer': 0.0,
            'control_dt_s': self._average_policy_dt_s(),
            'control_fstep_count': int(getattr(self, '_policy_hold_steps', 1)),
            'raw_action_delay_ticks': 0,
            'action_stale_ticks': 0,
            'action_age_ticks': 0,
            'action_ready_missed': 0,
            'used_fallback_action': 0,
            'policy_action_delay_steps': 0,
            'policy_action_age_steps': 0,
            'policy_action_ready_missed': 0,
            'policy_action_used_fallback': 0,
            'policy_action_dropped_stale': 0,
            'control_steer_delta_norm': 0.0,
            'control_accel_norm': 0.0,
            'throttle': 0.0,
            'brake': 0.0,
            'terminal_reason': 'error',
        }

    def close(self):
        try:
            self._fstep.close()
        except Exception:
            pass
        try:
            self._vinfo_close_all()
        except Exception:
            pass
        try:
            self._collisions.close()
        except Exception:
            pass
        if self._camera_receiver is not None:
            try:
                self._camera_receiver.close()
            except Exception:
                pass
        for m in self._manuals:
            try:
                m.close()
            except Exception:
                pass


def make_env(index, config, sim_host='127.0.0.1', fstep_port=9093,
             vinfo_port=9092, manual_port=9095, instance_id=0,
             native_ctrl_port=None, native_suite_path=None):
    """Factory function for creating MoraiRacingNumeric environments.

    Args:
        index: environment index (0-based)
        config: GTSophyConfig instance
        sim_host: simulator server IP
        fstep_port: TCP fstep port for this instance
        vinfo_port: Vehicle Info UDP port for this instance
        manual_port: ManualControl UDP port for this instance
        instance_id: harness instance ID for reset

    Returns:
        MoraiRacingNumeric instance
    """
    return MoraiRacingNumeric(
        sim_host=sim_host,
        fstep_port=fstep_port,
        vinfo_port=vinfo_port,
        manual_port=manual_port,
        max_steps=config.max_steps,
        spawn_idx=(config.spawn_idx[index] if isinstance(config.spawn_idx, list)
                   else config.spawn_idx),
        sim_fps=config.sim_fps,
        index=index,
        obs_dim=config.obs_dim,
        track_data_path=getattr(config, 'track_data_path', None),
        pitin_track_data_path=getattr(config, 'pitin_track_data_path', None),
        pitout_track_data_path=getattr(config, 'pitout_track_data_path', None),
        harness_host=sim_host,
        instance_id=instance_id,
        native_ctrl_port=native_ctrl_port,
        native_suite_path=native_suite_path,
    )

