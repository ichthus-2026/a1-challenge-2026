#!/usr/bin/env python3
"""Run a checkpoint on the competition UDP variable path.

This is intentionally narrower than ``run_checkpoint_inference.py --variable-mode``:

- input: base VehicleInfo UDP only
- output: ManualControl UDP only
- no FixedStep
- no native-control SaveData / by-id ManualControl
- local ``perf_counter_ns`` timestamps for profiling

The script reuses the training env's observation builder, including Yongin
lookahead/ghost/slip-estimator features, but drives the simulator through the
same UDP ports intended for competition deployment.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_checkpoint_inference as infer  # noqa: E402
from gtsophy_sac.model import QRSACAgent  # noqa: E402
from morai_rl.env import MoraiMultiCarInstance  # noqa: E402
from morai_rl.transport import ManualControlSender  # noqa: E402


CSV_FIELDS = [
    "step",
    "t_s",
    "send_ns",
    "recv_ns",
    "recv_after_send_ms",
    "x",
    "y",
    "raw_z",
    "route_z",
    "z_residual_m",
    "z_offset_m",
    "corrected_z",
    "corrected_z_residual_m",
    "yaw_deg",
    "speed_kmh",
    "progress",
    "total_progress",
    "action_delta_steer",
    "action_accel",
    "cmd_steer",
    "cmd_throttle",
    "cmd_brake",
    "vinfo_ctrl_thr",
    "vinfo_ctrl_brake",
    "vinfo_ctrl_steer",
    "yaw_rate",
    "echo_match",
    "launch_guard",
]


class ResourceUsageLogger:
    def __init__(self, *, interval_s: float, device: torch.device) -> None:
        self.interval_s = max(0.5, float(interval_s))
        self.device = device
        self.last_emit = 0.0
        self.psutil = None
        self.process = None
        try:
            import psutil  # type: ignore

            self.psutil = psutil
            self.process = psutil.Process(os.getpid())
            self.process.cpu_percent(None)
            psutil.cpu_percent(None)
        except Exception:
            self.psutil = None
            self.process = None

    def _gpu_stats(self) -> dict:
        stats = {
            "vram_alloc_mb": None,
            "vram_reserved_mb": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
        }
        try:
            if self.device.type != "cuda" or not torch.cuda.is_available():
                return stats
            index = self.device.index
            if index is None:
                index = torch.cuda.current_device()
            stats["vram_alloc_mb"] = torch.cuda.memory_allocated(index) / (1024.0 * 1024.0)
            stats["vram_reserved_mb"] = torch.cuda.memory_reserved(index) / (1024.0 * 1024.0)
            free_b, total_b = torch.cuda.mem_get_info(index)
            stats["vram_used_mb"] = (total_b - free_b) / (1024.0 * 1024.0)
            stats["vram_total_mb"] = total_b / (1024.0 * 1024.0)
        except Exception:
            pass
        return stats

    def maybe_emit(self, *, step: int) -> bool:
        now = time.monotonic()
        if now - self.last_emit < self.interval_s:
            return False
        self.last_emit = now
        proc_cpu = sys_cpu = ram_proc_mb = ram_used_mb = ram_total_mb = None
        if self.psutil is not None and self.process is not None:
            try:
                proc_cpu = self.process.cpu_percent(None)
                sys_cpu = self.psutil.cpu_percent(None)
                ram_proc_mb = self.process.memory_info().rss / (1024.0 * 1024.0)
                vm = self.psutil.virtual_memory()
                ram_used_mb = (vm.total - vm.available) / (1024.0 * 1024.0)
                ram_total_mb = vm.total / (1024.0 * 1024.0)
            except Exception:
                pass
        gpu = self._gpu_stats()

        def fmt(value, suffix="", digits=1):
            if value is None:
                return "na"
            return f"{float(value):.{digits}f}{suffix}"

        print(
            "[resource "
            f"step={step}] "
            f"proc_cpu={fmt(proc_cpu, '%')} "
            f"sys_cpu={fmt(sys_cpu, '%')} "
            f"proc_ram={fmt(ram_proc_mb, 'MB')} "
            f"sys_ram={fmt(ram_used_mb, 'MB')}/{fmt(ram_total_mb, 'MB')} "
            f"vram_alloc={fmt(gpu['vram_alloc_mb'], 'MB')} "
            f"vram_reserved={fmt(gpu['vram_reserved_mb'], 'MB')} "
            f"vram_used={fmt(gpu['vram_used_mb'], 'MB')}/{fmt(gpu['vram_total_mb'], 'MB')}",
            flush=True,
        )
        return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a checkpoint using competition VehicleInfo + ManualControl UDP."
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config-yaml", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--veh-info-port", type=int, default=9090)
    p.add_argument("--manual-port", type=int, default=9091)
    p.add_argument("--steps", type=int, default=300, help="0 means run forever")
    p.add_argument("--device", default="cuda")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--profile", type=Path, default=None)
    p.add_argument("--echo-tol", type=float, default=0.02)
    p.add_argument("--initial-brake-s", type=float, default=0.2)
    p.add_argument("--final-neutral-s", type=float, default=0.3)
    p.add_argument("--fake-fstep-port", type=int, default=50000,
                   help="Unused placeholder so env-created helper ports do not collide with 9090/9091.")
    p.add_argument("--max-throttle", type=float, default=1.0)
    p.add_argument("--max-brake", type=float, default=1.0)
    p.add_argument("--max-abs-steer", type=float, default=1.0)
    p.add_argument("--stop-on-stuck", action="store_true",
                   help="Stop when the car is effectively dead: low speed and no progress.")
    p.add_argument("--stuck-after-steps", type=int, default=150)
    p.add_argument("--stuck-window-steps", type=int, default=90)
    p.add_argument("--stuck-speed-kmh", type=float, default=1.0)
    p.add_argument("--stuck-progress-eps", type=float, default=5e-4)
    p.add_argument("--launch-heading-guard", action="store_true",
                   help="Use a conservative map-heading controller during launch before handing to the actor.")
    p.add_argument("--launch-guard-max-steps", type=int, default=180)
    p.add_argument("--launch-guard-progress", type=float, default=0.02,
                   help="Disable launch guard after this progress gain.")
    p.add_argument("--launch-guard-min-speed-kmh", type=float, default=60.0,
                   help="Disable launch guard once speed reaches this value.")
    p.add_argument("--launch-guard-lookahead-m", type=float, default=20.0)
    p.add_argument("--launch-guard-steer-divisor-deg", type=float, default=25.0)
    p.add_argument("--launch-guard-max-steer", type=float, default=0.16)
    p.add_argument("--launch-guard-throttle", type=float, default=0.90)
    p.add_argument("--launch-guard-log-every", type=int, default=20)
    p.add_argument("--initial-vinfo-timeout-s", type=float, default=0.0,
                   help="Seconds to wait for the first VehicleInfo packet. <=0 waits forever.")
    p.add_argument("--initial-vinfo-log-every-s", type=float, default=5.0,
                   help="Log interval while waiting for the first VehicleInfo packet.")
    p.add_argument("--resource-log-every-s", type=float, default=5.0,
                   help="Emit lightweight CPU/RAM/VRAM and E2E evidence logs every N seconds.")
    p.add_argument("--no-resource-log", dest="resource_log", action="store_false",
                   help="Disable CPU/RAM/VRAM resource logs.")
    p.set_defaults(resource_log=True)
    return p.parse_args()


def speed_kmh(vinfo: dict) -> float:
    return math.sqrt(
        float(vinfo.get("vx", 0.0) or 0.0) ** 2
        + float(vinfo.get("vy", 0.0) or 0.0) ** 2
        + float(vinfo.get("vz", 0.0) or 0.0) ** 2
    ) * 3.6


def recv_latest(env: MoraiMultiCarInstance, timeout_s: float) -> tuple[dict | None, int | None]:
    deadline = time.perf_counter() + max(float(timeout_s), 0.0)
    latest = None
    latest_ns = None
    while time.perf_counter() < deadline:
        vehicles = env._vinfo_recv_all(timeout=0.001)
        now_ns = time.perf_counter_ns()
        for v in vehicles:
            if v.get("id") in ("Car_1", "", None):
                latest = v
                latest_ns = now_ns
            elif latest is None:
                latest = v
                latest_ns = now_ns
        if latest is not None:
            for _ in range(8):
                more = env._vinfo_recv_all(timeout=0.0)
                if not more:
                    break
                now_ns = time.perf_counter_ns()
                for v in more:
                    if v.get("id") in ("Car_1", "", None):
                        latest = v
                        latest_ns = now_ns
                    elif latest is None:
                        latest = v
                        latest_ns = now_ns
            return latest, latest_ns
    return latest, latest_ns


def wait_initial_vinfo(
    env: MoraiMultiCarInstance,
    timeout_s: float = 0.0,
    log_every_s: float = 5.0,
) -> dict:
    env._vinfo_open_all()
    env._vinfo_drain_all()
    deadline = None
    if timeout_s and timeout_s > 0.0:
        deadline = time.perf_counter() + float(timeout_s)
    next_log = time.perf_counter()
    log_interval = max(float(log_every_s), 0.5)
    while deadline is None or time.perf_counter() < deadline:
        got, _ = recv_latest(env, 0.05)
        if got is not None:
            return got
        now = time.perf_counter()
        if now >= next_log:
            if deadline is None:
                print("[CompetitionVariable] waiting for initial VehicleInfo...", flush=True)
            else:
                remaining = max(0.0, deadline - now)
                print(
                    f"[CompetitionVariable] waiting for initial VehicleInfo... remaining={remaining:.1f}s",
                    flush=True,
                )
            next_log = now + log_interval
        time.sleep(1.0 / 60.0)
    raise SystemExit("[CompetitionVariable] no VehicleInfo received")


def resolve_repo_path(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    path = Path(text)
    if path.is_absolute():
        return str(path)
    return str((ROOT / path).resolve())


def apply_absolute_map_paths(config) -> None:
    for name in ("track_data_path", "pitin_track_data_path", "pitout_track_data_path"):
        if hasattr(config, name):
            setattr(config, name, resolve_repo_path(getattr(config, name)))


def make_env(args: argparse.Namespace, config) -> MoraiMultiCarInstance:
    return MoraiMultiCarInstance(
        instance_id=0,
        sim_host=args.host,
        fstep_port=int(args.fake_fstep_port),
        vinfo_port=int(args.veh_info_port),
        n_cars=1,
        config=config,
        env_start_idx=0,
        terminate_on_collision=False,
        terminate_on_off_track=False,
        terminate_on_wall_contact=False,
        terminate_on_impact=False,
        terminate_on_hard_out_of_bounds=False,
        off_track_jam_steps=0,
        wall_contact_jam_steps=0,
        scenario_reset_on_any_done=False,
        teleport_reset_on_done=False,
        native_ctrl_port=None,
    )


def make_control(action, prev_steer: float, delta_scale: float, idle_throttle: float, args):
    raw_delta = float(np.clip(action[0], -1.0, 1.0))
    steer = float(np.clip(prev_steer + raw_delta * delta_scale,
                          -args.max_abs_steer, args.max_abs_steer))
    accel_raw = float(np.clip(action[1], -1.0, 1.0))
    if accel_raw >= 0.0:
        throttle = max(float(idle_throttle), accel_raw)
        brake = 0.0
    else:
        throttle = 0.0
        brake = -accel_raw
    return {
        "steer": steer,
        "throttle": float(np.clip(throttle, 0.0, args.max_throttle)),
        "brake": float(np.clip(brake, 0.0, args.max_brake)),
        "raw_delta": raw_delta,
        "accel_raw": accel_raw,
    }


def angle_diff_deg(target_deg: float, current_deg: float) -> float:
    diff = float(target_deg) - float(current_deg)
    while diff > 180.0:
        diff -= 360.0
    while diff < -180.0:
        diff += 360.0
    return diff


def launch_heading_guard_control(
    env: MoraiMultiCarInstance,
    vinfo: dict,
    control: dict,
    *,
    step: int,
    total_progress: float,
    start_total_progress: float,
    speed: float,
    args: argparse.Namespace,
) -> tuple[dict, bool]:
    if not args.launch_heading_guard:
        return control, False
    if step >= int(args.launch_guard_max_steps):
        return control, False
    if (total_progress - start_total_progress) >= float(args.launch_guard_progress):
        return control, False
    if speed >= float(args.launch_guard_min_speed_kmh):
        return control, False

    geo = env._geo
    x = float(vinfo.get("x", 0.0) or 0.0)
    y = float(vinfo.get("y", 0.0) or 0.0)
    yaw = float(vinfo.get("rot_z", 0.0) or 0.0)
    idx = int(geo.nearest_centerline_idx(x, y))
    target_idx = int(geo.find_idx_at_distance(idx, float(args.launch_guard_lookahead_m)))
    target = geo._centerline[target_idx]
    desired_yaw = math.degrees(math.atan2(float(target[1]) - y, float(target[0]) - x))
    heading_err = angle_diff_deg(desired_yaw, yaw)
    divisor = max(float(args.launch_guard_steer_divisor_deg), 1e-6)
    steer = float(np.clip(
        heading_err / divisor,
        -float(args.launch_guard_max_steer),
        float(args.launch_guard_max_steer),
    ))
    guarded = dict(control)
    guarded["steer"] = float(np.clip(steer, -args.max_abs_steer, args.max_abs_steer))
    guarded["throttle"] = float(np.clip(
        max(float(args.launch_guard_throttle), control["throttle"]),
        0.0,
        args.max_throttle,
    ))
    guarded["brake"] = 0.0
    guarded["accel_raw"] = max(float(control["accel_raw"]), guarded["throttle"])
    guarded["launch_heading_err_deg"] = heading_err
    guarded["launch_target_idx"] = target_idx
    return guarded, True


def controls_close(vinfo: dict, control: dict, tol: float) -> bool:
    return (
        abs(float(vinfo.get("throttle", 0.0) or 0.0) - control["throttle"]) <= tol
        and abs(float(vinfo.get("brake", 0.0) or 0.0) - control["brake"]) <= tol
        and abs(float(vinfo.get("steer_angle", 0.0) or 0.0) - control["steer"]) <= tol
    )


def update_obs_from_vinfo(env: MoraiMultiCarInstance, vinfo: dict, prev_steer: float, prev_accel: float):
    progress, env._last_cl_idxs[0] = env._geo.get_track_progress_sequential(
        vinfo["x"], vinfo["y"], env._last_cl_idxs[0])
    env._last_vinfos[0] = vinfo
    env._last_progresses[0] = float(progress)
    env._step_counts[0] += 1
    env._episode_lengths[0] += 1
    env._prev_steers[0] = float(prev_steer)
    env._prev_accels[0] = float(prev_accel)
    obs, _ = env._snapshot_car(0)
    return obs, float(progress)


def z_diagnostics(env: MoraiMultiCarInstance, vinfo: dict) -> dict[str, float | str]:
    features = env._features[0] if getattr(env, "_features", None) else None
    raw_z = float(vinfo.get("z", 0.0) or 0.0)
    offset = float(getattr(features, "_lookahead_z_offset", 0.0) or 0.0)
    corrected_z = raw_z + offset

    route_z = None
    nearest_route_z = getattr(features, "_nearest_route_z", None)
    if callable(nearest_route_z):
        route_z = nearest_route_z(float(vinfo.get("x", 0.0) or 0.0),
                                  float(vinfo.get("y", 0.0) or 0.0))

    if route_z is None:
        return {
            "raw_z": raw_z,
            "route_z": "",
            "z_residual_m": "",
            "z_offset_m": offset,
            "corrected_z": corrected_z,
            "corrected_z_residual_m": "",
        }

    route_z = float(route_z)
    return {
        "raw_z": raw_z,
        "route_z": route_z,
        "z_residual_m": raw_z - route_z,
        "z_offset_m": offset,
        "corrected_z": corrected_z,
        "corrected_z_residual_m": corrected_z - route_z,
    }


def fmt_z(value: float | str) -> str:
    return "-" if value == "" else f"{float(value):.3f}"


def write_profile_header(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = path.open("w", newline="")
    writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
    writer.writeheader()
    return fp, writer


def main() -> int:
    args = parse_args()
    if args.stochastic:
        args.deterministic = False

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = infer.build_config(ckpt)
    del ckpt
    infer.apply_training_yaml(config, args.config_yaml)
    apply_absolute_map_paths(config)
    print(
        f"[CompetitionVariable] map_paths "
        f"track={getattr(config, 'track_data_path', None)} "
        f"pitin={getattr(config, 'pitin_track_data_path', None)} "
        f"pitout={getattr(config, 'pitout_track_data_path', None)}",
        flush=True,
    )

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    resource_logger = (
        ResourceUsageLogger(interval_s=float(args.resource_log_every_s), device=device)
        if bool(args.resource_log)
        else None
    )
    agent = QRSACAgent(config.obs_dim, config.action_dim, config, device=device)
    agent.load(str(args.checkpoint), resume_optimizers=False)
    agent.actor.eval()

    use_gru = bool(getattr(agent, "_actor_is_recurrent", False))
    hidden = None
    if use_gru:
        hidden = torch.zeros(1, 1, int(getattr(config, "gru_hidden_dim", 256)), device=device)
        print(f"[CompetitionVariable] GRU enabled hidden_dim={hidden.shape[-1]}", flush=True)

    env = make_env(args, config)
    manual = ManualControlSender(host=args.host, port=args.manual_port)
    profile_fp = None
    writer = None
    if args.profile:
        profile_fp, writer = write_profile_header(args.profile)

    hold = max(1, int(getattr(config, "policy_hold_steps", 1) or 1))
    sim_fps = max(float(getattr(config, "sim_fps", 30) or 30), 1.0)
    timing_mode = str(getattr(config, "timing_mode", "fixed_hold") or "fixed_hold").lower()
    if timing_mode == "fractional_sensor_policy":
        policy_hz = float(getattr(config, "policy_hz", 0.0) or 0.0)
        if policy_hz <= 0.0:
            policy_hz = float(getattr(config, "sensor_hz", 0.0) or 0.0)
        control_dt = 1.0 / max(policy_hz, 1e-6)
    else:
        control_dt = hold / sim_fps
    delta_scale = float(getattr(config, "delta_steer_scale", 0.12) or 0.12)
    idle_throttle = float(getattr(env, "IDLE_THROTTLE", 0.15))

    print(
        f"[CompetitionVariable] checkpoint={args.checkpoint} host={args.host} "
        f"vinfo={args.veh_info_port} manual={args.manual_port} "
        f"sim_fps={sim_fps:g} hold={hold} control_dt={control_dt:.4f}s "
        f"delta_scale={delta_scale:g} device={device}",
        flush=True,
    )
    print(
        "[e2e] "
        "pipeline=vehicle_info_udp+map_geometry->policy_forward->manual_control_udp "
        "output=throttle/brake/steer "
        f"obs_dim={config.obs_dim} action_dim={config.action_dim} device={device}",
        flush=True,
    )

    try:
        if args.initial_brake_s > 0:
            end = time.perf_counter() + args.initial_brake_s
            while time.perf_counter() < end:
                manual.send(throttle=0.0, brake=0.2, steering=0.0)
                time.sleep(1.0 / 30.0)

        vinfo = wait_initial_vinfo(
            env,
            timeout_s=float(args.initial_vinfo_timeout_s),
            log_every_s=float(args.initial_vinfo_log_every_s),
        )
        obs, _ = env._reset_car(0, vinfo)
        obs = obs.astype(np.float32, copy=False)
        initial_z_diag = z_diagnostics(env, vinfo)
        print(
            "[CompetitionVariable] initial_z "
            f"raw={fmt_z(initial_z_diag['raw_z'])} "
            f"route={fmt_z(initial_z_diag['route_z'])} "
            f"raw_resid={fmt_z(initial_z_diag['z_residual_m'])} "
            f"offset={fmt_z(initial_z_diag['z_offset_m'])} "
            f"corrected_resid={fmt_z(initial_z_diag['corrected_z_residual_m'])}",
            flush=True,
        )
        prev_steer = 0.0
        prev_accel = 0.0
        lap_count = 0
        last_progress = float(env._last_progresses[0])
        start_total_progress = last_progress
        start = time.perf_counter()
        deadline = start
        step = 0
        stuck_window = deque(maxlen=max(2, int(args.stuck_window_steps)))
        stop_reason = None

        while args.steps == 0 or step < args.steps:
            obs_batch = np.expand_dims(obs, 0).astype(np.float32, copy=False)
            forward_started_at = time.perf_counter()
            if use_gru:
                actions, hidden = agent.select_action_batch(
                    obs_batch, deterministic=args.deterministic, hidden=hidden)
            else:
                actions = agent.select_action_batch(
                    obs_batch, deterministic=args.deterministic)
            forward_ms = 1000.0 * (time.perf_counter() - forward_started_at)
            action = actions[0]
            control = make_control(action, prev_steer, delta_scale, idle_throttle, args)
            pre_spd = speed_kmh(vinfo)
            current_total_progress = lap_count + last_progress
            control, launch_guard_active = launch_heading_guard_control(
                env,
                vinfo,
                control,
                step=step,
                total_progress=current_total_progress,
                start_total_progress=start_total_progress,
                speed=pre_spd,
                args=args,
            )

            send_ns = time.perf_counter_ns()
            manual.send(
                throttle=control["throttle"],
                brake=control["brake"],
                steering=control["steer"],
            )

            latest, recv_ns = recv_latest(env, control_dt * 1.5)
            if latest is None:
                print(f"[CompetitionVariable] step={step} no VehicleInfo", flush=True)
                latest = vinfo
                recv_ns = time.perf_counter_ns()
            else:
                vinfo = latest

            prev_steer = control["steer"]
            prev_accel = control["accel_raw"]
            obs, progress = update_obs_from_vinfo(env, vinfo, prev_steer, prev_accel)
            obs = obs.astype(np.float32, copy=False)
            if progress < 0.2 and last_progress > 0.8:
                lap_count += 1
            last_progress = progress
            total_progress = lap_count + progress
            spd = speed_kmh(vinfo)
            echo_match = controls_close(vinfo, control, args.echo_tol)
            stuck_window.append((step, spd, total_progress, vinfo.get("x", 0.0), vinfo.get("y", 0.0)))
            z_diag = z_diagnostics(env, vinfo)

            if writer is not None:
                writer.writerow({
                    "step": step,
                    "t_s": time.perf_counter() - start,
                    "send_ns": send_ns,
                    "recv_ns": recv_ns,
                    "recv_after_send_ms": (recv_ns - send_ns) / 1e6 if recv_ns else "",
                    "x": vinfo.get("x", 0.0),
                    "y": vinfo.get("y", 0.0),
                    "raw_z": z_diag["raw_z"],
                    "route_z": z_diag["route_z"],
                    "z_residual_m": z_diag["z_residual_m"],
                    "z_offset_m": z_diag["z_offset_m"],
                    "corrected_z": z_diag["corrected_z"],
                    "corrected_z_residual_m": z_diag["corrected_z_residual_m"],
                    "yaw_deg": vinfo.get("rot_z", 0.0),
                    "speed_kmh": spd,
                    "progress": progress,
                    "total_progress": total_progress,
                    "action_delta_steer": float(action[0]),
                    "action_accel": float(action[1]),
                    "cmd_steer": control["steer"],
                    "cmd_throttle": control["throttle"],
                    "cmd_brake": control["brake"],
                    "vinfo_ctrl_thr": vinfo.get("throttle", 0.0),
                    "vinfo_ctrl_brake": vinfo.get("brake", 0.0),
                    "vinfo_ctrl_steer": vinfo.get("steer_angle", 0.0),
                    "yaw_rate": vinfo.get("ang_vz", 0.0),
                    "echo_match": int(echo_match),
                    "launch_guard": int(launch_guard_active),
                })
                profile_fp.flush()

            if (launch_guard_active
                    and step % max(1, int(args.launch_guard_log_every)) == 0):
                print(
                    f"[launch_guard step={step:05d}] "
                    f"pre_speed={pre_spd:5.1f}km/h "
                    f"progress_gain={(current_total_progress - start_total_progress):.4f} "
                    f"heading_err={control.get('launch_heading_err_deg', 0.0):+.2f}deg "
                    f"target_idx={control.get('launch_target_idx', -1)} "
                    f"cmd=({control['throttle']:.2f},{control['brake']:.2f},{control['steer']:.3f})",
                    flush=True,
                )

            if step % max(1, args.log_every) == 0:
                print(
                    f"[cv step={step:05d}] speed={spd:6.1f}km/h "
                    f"prog={progress:.3f} cmd=({control['throttle']:.2f},"
                    f"{control['brake']:.2f},{control['steer']:.3f}) "
                    f"z_raw={float(z_diag['raw_z']):.1f} "
                    f"z_route={float(z_diag['route_z']) if z_diag['route_z'] != '' else float('nan'):.1f} "
                    f"z_off={float(z_diag['z_offset_m']):+.1f} "
                    f"echo=({float(vinfo.get('throttle', 0.0) or 0.0):.2f},"
                    f"{float(vinfo.get('brake', 0.0) or 0.0):.2f},"
                    f"{float(vinfo.get('steer_angle', 0.0) or 0.0):.3f}) "
                    f"match={int(echo_match)}",
                    flush=True,
                )

            if resource_logger is not None and resource_logger.maybe_emit(step=step):
                print(
                    "[e2e "
                    f"step={step}] "
                    "input_camera=n/a "
                    "input_vinfo=yes "
                    "input_map=yes "
                    "model_forward=yes "
                    f"forward_ms={forward_ms:.2f} "
                    f"output_thr={control['throttle']:.3f} "
                    f"output_brk={control['brake']:.3f} "
                    f"output_steer={control['steer']:+.3f} "
                    "sent=yes transport=udp_manual",
                    flush=True,
                )

            if args.stop_on_stuck and step >= args.stuck_after_steps and len(stuck_window) == stuck_window.maxlen:
                min_progress = min(item[2] for item in stuck_window)
                max_progress = max(item[2] for item in stuck_window)
                max_speed = max(item[1] for item in stuck_window)
                if max_speed < args.stuck_speed_kmh and (max_progress - min_progress) < args.stuck_progress_eps:
                    first = stuck_window[0]
                    last = stuck_window[-1]
                    stop_reason = (
                        "stuck "
                        f"window_steps={len(stuck_window)} "
                        f"speed_max={max_speed:.2f}km/h "
                        f"progress_delta={(max_progress - min_progress):.6f} "
                        f"from_step={first[0]} to_step={last[0]} "
                        f"xy=({float(last[3]):.2f},{float(last[4]):.2f}) "
                        f"total_progress={total_progress:.6f}"
                    )
                    print(f"[CompetitionVariable] stop_reason={stop_reason}", flush=True)
                    break

            step += 1
            deadline += control_dt
            sleep_s = deadline - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

    finally:
        if args.final_neutral_s > 0:
            end = time.perf_counter() + args.final_neutral_s
            while time.perf_counter() < end:
                manual.send(throttle=0.0, brake=0.0, steering=0.0)
                time.sleep(1.0 / 30.0)
        if profile_fp is not None:
            profile_fp.close()
        manual.close()
        env.close()

    if args.profile:
        print(f"[CompetitionVariable] profile={args.profile}", flush=True)
    if stop_reason:
        print(f"[CompetitionVariable] final_stop_reason={stop_reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
