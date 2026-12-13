#!/usr/bin/env python3
"""Run vision checkpoint inference in real time (variable step).

The simulator runs freely; this script reads VehicleInfo + Camera UDP,
computes actions from a vision checkpoint, and sends ManualControl UDP.

Use the PowerShell wrappers under weights/vision_dinov3_1vs3 for the
submitted local Sangam runs.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import random
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
tools_dir = ROOT / "tools"
if str(tools_dir) not in sys.path:
    sys.path.insert(0, str(tools_dir))

# ?? Features-mode dispatch ?????????????????????????????????????????????
# Pick 22-proprio (solo22) vs 31-proprio (ghost) layout BEFORE any
# morai_rl.features import. If a checkpoint is available, infer the mode from
# its metadata so DINOv3/region-token actors use the ghost 582/574 layout while
# older pre-ghost vision hybrid checkpoints still default to solo22.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--features-mode", choices=["ghost", "solo22"], default=None)
_pre_parser.add_argument("--checkpoint", type=Path, default=None)
_pre_parser.add_argument("--run-dir", type=Path, default=None)
_pre_args, _ = _pre_parser.parse_known_args()


def _pre_resolve_checkpoint(args) -> Path | None:
    if args.checkpoint is not None:
        return args.checkpoint
    if args.run_dir is None:
        return None
    ckpt_dir = args.run_dir / "checkpoints"
    candidates = []
    for path in ckpt_dir.glob("agent_*.pt"):
        try:
            step = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _pre_infer_features_mode(ckpt_path: Path | None) -> str:
    if ckpt_path is None:
        return "solo22"
    try:
        import torch as _torch

        ckpt = _torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        snapshot = dict(ckpt.get("config_snapshot", {}) or {})
        train_args = dict(ckpt.get("train_args", {}) or {})

        def g(key, default=None):
            val = snapshot.get(key, None)
            if val is not None:
                return val
            val = train_args.get(key, None)
            return default if val is None else val

        arch = str(g("vision_arch", "") or "").strip().lower()
        obs_dim = int(g("obs_dim", 0) or 0)
        actor_dim = int(g("actor_proprio_dim", g("vision_actor_numeric_dim", 0)) or 0)
        if arch in {"dinov3_recurrent_hybrid", "region_token_residual"}:
            return "ghost"
        if obs_dim >= 582 or actor_dim in {574, 700}:
            return "ghost"
    except Exception:
        pass
    return "solo22"


if _pre_args.features_mode is not None:
    os.environ["MORAI_FEATURES_MODE"] = _pre_args.features_mode
else:
    os.environ.setdefault(
        "MORAI_FEATURES_MODE",
        _pre_infer_features_mode(_pre_resolve_checkpoint(_pre_args)),
    )

import numpy as np
import torch
from PIL import Image, ImageDraw

from gtsophy_sac.config import GTSophyConfig
from gtsophy_sac.vision_agent import VisionQRSACAgent
from morai_gt7_sophy.agent import (
    GT7SophyVisionAgent,
    TeacherStateHybridVisionAgent,
    TeacherStateRecurrentHybridVisionAgent,
)
from morai_gt7_sophy.vision_adapter import (
    GT7_ACTOR_PROPRIO_DIM,
    GT7_CRITIC_NUMERIC_DIM,
    GT7SophyVisionInputAdapter,
    normalizer_sidecar_path,
)
from morai_rl.features import FeatureBuilder, MC7_DIRECT657_OBS_DIM, OBS_DIM
from morai_rl.camera_udp import MultiCameraUdpReceiver
from morai_rl.reward import RewardComputer
from morai_rl.track_geometry import TrackGeometry
from morai_rl.transport import (
    ManualControlSender,
    TransformControlSender,
    VehicleInfoReceiver,
)
from morai_rl.vision_obs import (
    DEPLOY_ACTOR_STATE_DIM,
    build_actor_image,
    build_state_vision_inputs,
    extract_deploy_actor_state_numeric,
    preprocess_actor_image,
)
IDLE_THROTTLE = 0.15
DINO_RECURRENT_ARCH = "dinov3_recurrent_hybrid"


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

    def maybe_emit(self, emit, *, step: int) -> None:
        now = time.monotonic()
        if now - self.last_emit < self.interval_s:
            return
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

        emit(
            "[resource "
            f"step={step}] "
            f"proc_cpu={fmt(proc_cpu, '%')} "
            f"sys_cpu={fmt(sys_cpu, '%')} "
            f"proc_ram={fmt(ram_proc_mb, 'MB')} "
            f"sys_ram={fmt(ram_used_mb, 'MB')}/{fmt(ram_total_mb, 'MB')} "
            f"vram_alloc={fmt(gpu['vram_alloc_mb'], 'MB')} "
            f"vram_reserved={fmt(gpu['vram_reserved_mb'], 'MB')} "
            f"vram_used={fmt(gpu['vram_used_mb'], 'MB')}/{fmt(gpu['vram_total_mb'], 'MB')}"
        )


class PatchHeatmapViewer:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        max_hz: float = 5.0,
        alpha: float = 0.55,
        dot_threshold: float = 0.5,
        dot_radius: int = 8,
        gate_mode: str = "soft",
        gate_threshold: float = 0.5,
        gate_sharpness: float = 20.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.max_hz = max(0.1, float(max_hz))
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.dot_threshold = float(np.clip(dot_threshold, 0.0, 1.0))
        self.dot_radius = max(1, int(dot_radius))
        self.gate_mode = "raw" if str(gate_mode).lower() == "raw" else "soft"
        self.gate_threshold = float(np.clip(gate_threshold, 0.0, 1.0))
        self.gate_sharpness = max(0.1, float(gate_sharpness))
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._meta: dict = {"ready": False}
        self._last_update = 0.0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    self._send_html()
                elif path == "/frame.jpg":
                    self._send_frame()
                elif path == "/meta.json":
                    self._send_meta()
                else:
                    self.send_error(404)

            def _send_html(self):
                body = b"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>DINO Patch Heatmap</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: sans-serif; }
    #wrap { display: grid; place-items: center; min-height: 100vh; }
    img { max-width: 100vw; max-height: calc(100vh - 48px); image-rendering: auto; }
    #meta { position: fixed; left: 12px; top: 10px; background: rgba(0,0,0,.65);
            padding: 8px 10px; border-radius: 4px; font: 13px/1.35 monospace; }
  </style>
</head>
<body>
  <div id="meta">waiting...</div>
  <div id="wrap"><img id="frame" alt="patch heatmap"></div>
  <script>
    const img = document.getElementById("frame");
    const meta = document.getElementById("meta");
    async function refresh() {
      const t = Date.now();
      img.src = "/frame.jpg?t=" + t;
      try {
        const r = await fetch("/meta.json?t=" + t, {cache: "no-store"});
        const m = await r.json();
        meta.textContent =
          "exists=" + Number(m.exists_prob ?? 0).toFixed(3) +
          " max_patch=" + Number(m.patch_max ?? 0).toFixed(3) +
          " raw_max=" + Number(m.patch_raw_max ?? 0).toFixed(3) +
          " gate=" + Number(m.exists_gate ?? 0).toFixed(3) +
          " mode=" + (m.gate_mode || "na") +
          " mean_patch=" + Number(m.patch_mean ?? 0).toFixed(3) +
          " dot=" + (m.dot_visible ? (Number(m.dot_prob ?? 0).toFixed(3) + "@(" + m.dot_x + "," + m.dot_y + ")") : "off") +
          " grid=" + (m.grid || "na") +
          " age_ms=" + Number(m.age_ms ?? 0).toFixed(0);
      } catch (e) {}
    }
    setInterval(refresh, 150);
    refresh();
  </script>
</body>
</html>"""
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_frame(self):
                with outer._lock:
                    jpeg = outer._jpeg
                if jpeg is None:
                    self.send_error(503, "heatmap not ready")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)

            def _send_meta(self):
                with outer._lock:
                    meta = dict(outer._meta)
                if "updated_at" in meta:
                    meta["age_ms"] = 1000.0 * max(0.0, time.time() - float(meta["updated_at"]))
                body = json.dumps(meta, sort_keys=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="patch-heatmap-viewer",
            daemon=True,
        )

    @property
    def url(self) -> str:
        host = self.host if self.host not in {"0.0.0.0", ""} else "127.0.0.1"
        return f"http://{host}:{self._server.server_address[1]}/"

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def update(self, frame_chw: np.ndarray, patch_prob, exists_prob) -> None:
        now = time.time()
        if now - self._last_update < 1.0 / self.max_hz:
            return
        self._last_update = now
        frame = np.asarray(frame_chw)
        if frame.ndim == 3 and frame.shape[0] == 3:
            frame = np.transpose(frame, (1, 2, 0))
        frame = np.ascontiguousarray(np.clip(frame, 0, 255), dtype=np.uint8)
        probs = patch_prob.detach().float().cpu().numpy() if torch.is_tensor(patch_prob) else np.asarray(patch_prob)
        probs = np.clip(probs.reshape(-1).astype(np.float32, copy=False), 0.0, 1.0)
        if probs.size == 0:
            return
        exists = exists_prob.detach().float().cpu().numpy() if torch.is_tensor(exists_prob) else np.asarray(exists_prob)
        exists_value = float(np.asarray(exists).reshape(-1)[0])
        if self.gate_mode == "raw":
            exists_gate = 1.0
        else:
            gate_arg = float(np.clip(self.gate_sharpness * (exists_value - self.gate_threshold), -60.0, 60.0))
            exists_gate = float(1.0 / (1.0 + math.exp(-gate_arg)))
        gated_probs = np.clip(probs * exists_gate, 0.0, 1.0)
        h, w = int(frame.shape[0]), int(frame.shape[1])
        grid_w = max(1, int(round(w / 16.0)))
        grid_h = max(1, int(round(h / 16.0)))
        if grid_w * grid_h != probs.size:
            aspect = max(float(w) / max(float(h), 1.0), 1e-6)
            grid_h = max(1, int(round(math.sqrt(float(probs.size) / aspect))))
            while grid_h > 1 and probs.size % grid_h != 0:
                grid_h -= 1
            grid_w = max(1, int(probs.size // grid_h))
        heat = gated_probs[: grid_w * grid_h].reshape(grid_h, grid_w)
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        heat_img = Image.fromarray((heat * 255.0).astype(np.uint8)).resize(
            (w, h),
            resampling,
        )
        heat_up = np.asarray(heat_img, dtype=np.float32) / 255.0
        alpha = (self.alpha * heat_up)[..., None]
        color = np.zeros_like(frame, dtype=np.float32)
        color[..., 0] = 255.0
        color[..., 1] = 220.0 * heat_up
        blended = frame.astype(np.float32) * (1.0 - alpha) + color * alpha
        out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        meta = {
            "ready": True,
            "updated_at": now,
            "exists_prob": exists_value,
            "exists_gate": exists_gate,
            "gate_mode": self.gate_mode,
            "gate_threshold": self.gate_threshold,
            "gate_sharpness": self.gate_sharpness,
            "patch_max": float(np.max(gated_probs)),
            "patch_mean": float(np.mean(gated_probs)),
            "patch_raw_max": float(np.max(probs)),
            "patch_raw_mean": float(np.mean(probs)),
            "grid": f"{grid_w}x{grid_h}",
        }
        max_idx = int(np.argmax(gated_probs[: grid_w * grid_h]))
        max_row = int(max_idx // grid_w)
        max_col = int(max_idx % grid_w)
        dot_x = int(round((max_col + 0.5) * float(w) / float(grid_w)))
        dot_y = int(round((max_row + 0.5) * float(h) / float(grid_h)))
        meta["dot_x"] = dot_x
        meta["dot_y"] = dot_y
        meta["dot_prob"] = float(gated_probs[max_idx])
        meta["dot_raw_prob"] = float(probs[max_idx])
        if self.gate_mode == "raw":
            meta["dot_visible"] = bool(float(gated_probs[max_idx]) >= self.dot_threshold)
        else:
            meta["dot_visible"] = bool(
                exists_value > self.gate_threshold
                and float(gated_probs[max_idx]) >= self.dot_threshold
            )
        if meta["dot_visible"]:
            draw = ImageDraw.Draw(out)
            r = self.dot_radius
            draw.ellipse(
                (dot_x - r, dot_y - r, dot_x + r, dot_y + r),
                outline=(0, 255, 255),
                width=3,
            )
            draw.line((dot_x - 2 * r, dot_y, dot_x + 2 * r, dot_y), fill=(255, 255, 255), width=2)
            draw.line((dot_x, dot_y - 2 * r, dot_x, dot_y + 2 * r), fill=(255, 255, 255), width=2)
        with self._lock:
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=82)
            self._jpeg = buf.getvalue()
            self._meta = meta


def parse_args():
    p = argparse.ArgumentParser(
        description="Run GT7-Sophy vision checkpoint inference in real time"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, default=None,
                     help="Path to model .pt file")
    src.add_argument("--run-dir", type=Path, default=None,
                     help=argparse.SUPPRESS)
    p.add_argument(
        "--features-mode",
        choices=["ghost", "solo22"],
        default=os.environ.get("MORAI_FEATURES_MODE", "solo22"),
        help="Features layout: solo22 (22-proprio, gyuil lineage) or "
             "ghost (31-proprio, main lineage). Default solo22 ??vision "
             "hybrid ckpts trained pre-ghost.",
    )
    p.add_argument("--host", required=True, help="Simulator host IP")
    p.add_argument("--veh-info-base", type=int, required=True)
    p.add_argument("--camera-base", type=int, required=True)
    p.add_argument("--manual-base", type=int, default=None,
                   help="Defaults to veh-info-base + 3")
    p.add_argument("--transform-base", type=int, default=None,
                   help="Defaults to manual-base + 1")
    p.add_argument("--hz", type=int, default=10,
                   help="Control send frequency")
    p.add_argument("--policy-hz", type=float, default=None,
                   help="Optional policy evaluation frequency. Defaults to --hz. "
                        "Set lower than --hz to enable wrapper-style action hold/interpolation.")
    p.add_argument("--async-wrapper", dest="async_wrapper", action="store_true",
                   help="Run policy evaluation in a background worker while the "
                        "main loop keeps sending control at --hz. Intended for "
                        "clock-driven wrapper runs such as 60Hz control / 20Hz policy.")
    p.add_argument("--no-async-wrapper", dest="async_wrapper", action="store_false",
                   help="Disable background policy evaluation")
    p.add_argument("--tick-source", choices=("clock", "camera", "paired"), default="clock",
                   help="Control tick source. 'clock' keeps the legacy wall-clock loop. "
                        "'camera' waits for a fresh camera frame each control tick and "
                        "aligns VehicleInfo to that frame. "
                        "'paired' waits for a fresh VehicleInfo packet and the nearest fresh "
                        "camera frame, then runs one policy step on that paired observation.")
    p.add_argument("--camera-align-grace-sec", type=float, default=0.04,
                   help="When --tick-source camera, keep polling VehicleInfo for this long "
                        "after a fresh camera frame arrives, then choose the closest packet "
                        "to the camera timestamp.")
    p.add_argument("--max-policy-camera-age-ms", type=float, default=0.0,
                   help="When >0, skip policy evaluation if the latest camera frame is "
                        "older than this many milliseconds. Useful for async 60/20 "
                        "runs where stale vision can destabilize control.")
    p.add_argument("--stale-camera-brake-after-ms", type=float, default=0.0,
                   help="When >0, apply a brake failsafe if the latest camera frame is "
                        "older than this many milliseconds. Requires "
                        "--max-policy-camera-age-ms to detect stale policy frames.")
    p.add_argument("--max-obs-skew-ms", type=float, default=0.0,
                   help="When >0 in paired mode, wait within camera-align-grace-sec for an "
                        "image/state pair whose receive-time skew is no larger than this. "
                        "0 disables the skew gate.")
    p.add_argument("--pose-predict", dest="pose_predict", action="store_true",
                   help="Dead-reckon VehicleInfo pose to compensate receive/control latency")
    p.add_argument("--no-pose-predict", dest="pose_predict", action="store_false",
                   help="Use raw VehicleInfo pose without latency compensation")
    p.add_argument("--pose-predict-max-sec", type=float, default=0.12,
                   help="Clamp pose prediction horizon to this many seconds")
    p.add_argument("--pose-predict-extra-sec", type=float, default=0.0,
                   help="Additional fixed prediction horizon in seconds")
    p.add_argument("--pose-predict-age-source", choices=("vinfo", "max_sensor"), default="vinfo",
                   help="Use VehicleInfo age only or max(VehicleInfo age, camera age)")
    p.add_argument("--steer-interp", choices=("linear", "hold"), default="linear",
                   help="When --policy-hz < --hz, interpolate steering between "
                        "policy steps or hold the last target steering command")
    p.add_argument("--target-steer-abs-limit", type=float, default=1.0,
                   help="Absolute clamp applied to the policy target steering before "
                        "interpolation. Use < 1.0 for more conservative variable-mode steering.")
    p.add_argument("--target-steer-rate-limit", type=float, default=0.0,
                   help="Max change in target steering per policy decision. "
                        "0 disables this limiter.")
    p.add_argument("--numeric-prev-control-source", choices=("vinfo", "command"),
                   default="vinfo",
                   help="Source for prev_steer/prev_accel inside the rebuilt 573-dim "
                        "numeric actor input. 'vinfo' preserves the legacy variable "
                        "runner behavior; 'command' uses the last commanded policy target.")
    p.add_argument("--manual-steer-scale", type=float, default=1.0,
                   help="Scale applied on UDP ManualControl steering before send; "
                        "use 1.0 for normalized [-1,1] MORAI UDP steering")
    p.add_argument("--command-resend-hz", type=float, default=0.0,
                   help="If > 0, resend the current command inside each control tick "
                        "at this frequency to better hold control under variable mode")
    p.add_argument("--steps", type=int, default=0,
                   help="0 means run forever")
    p.add_argument("--stop-after-laps", type=int, default=0,
                   help="Stop after this many completed laps; 0 disables")
    p.add_argument("--device", default="cuda")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--camera-timeout", type=float, default=10.0,
                   help="Wait this long for the first camera frame")
    p.add_argument("--wait-vinfo-forever", dest="wait_vinfo_forever", action="store_true",
                   help="Wait indefinitely for VehicleInfo (heartbeat every 5s); default ON")
    p.add_argument("--no-wait-vinfo-forever", dest="wait_vinfo_forever", action="store_false",
                   help="Disable indefinite wait (use --camera-timeout)")
    p.add_argument("--prime-throttle", type=float, default=IDLE_THROTTLE,
                   help="Throttle used while priming VehicleInfo at startup")
    p.add_argument("--prime-brake", type=float, default=0.0,
                   help="Brake used while priming VehicleInfo at startup")
    p.add_argument("--spawn-progress", type=float, default=None,
                   help="Optional centerline progress [0,1) for initial spawn placement")
    p.add_argument("--spawn-random-track", action="store_true",
                   help="Sample a random centerline progress for initial spawn placement")
    p.add_argument("--spawn-pose-json", type=Path, default=None,
                   help="JSON file with a 'slots' array for initial spawn placement")
    p.add_argument("--spawn-slot", type=int, default=None,
                   help="Slot number inside --spawn-pose-json")
    p.add_argument("--placement-repeats", type=int, default=3)
    p.add_argument("--placement-settle-sec", type=float, default=0.4)
    p.add_argument("--placement-tolerance", type=float, default=10.0)
    p.add_argument("--patch-heatmap-port", type=int, default=0,
                   help="If >0, serve live DINO region patch probability overlay on this HTTP port")
    p.add_argument("--patch-heatmap-host", default="0.0.0.0",
                   help="Bind host for --patch-heatmap-port")
    p.add_argument("--patch-heatmap-hz", type=float, default=5.0,
                   help="Maximum heatmap overlay update rate")
    p.add_argument("--patch-heatmap-alpha", type=float, default=0.55,
                   help="Max red overlay alpha for high-probability patches")
    p.add_argument("--patch-heatmap-dot-threshold", type=float, default=0.5,
                   help="Draw the target marker only when the gated max patch probability is at least this value")
    p.add_argument("--patch-heatmap-dot-radius", type=int, default=8,
                   help="Target marker radius in pixels")
    p.add_argument("--patch-heatmap-gate-mode", choices=["soft", "raw"], default="soft",
                   help="soft gates patch probabilities by exists; raw shows the original max-patch behavior")
    p.add_argument("--patch-heatmap-gate-threshold", type=float, default=0.5,
                   help="Exists probability threshold used by the soft patch heatmap gate")
    p.add_argument("--patch-heatmap-gate-sharpness", type=float, default=20.0,
                   help="Sigmoid sharpness for the exists soft gate")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--perf-log-every", type=int, default=0,
                   help="If > 0, emit periodic timing breakdown logs every N control steps")
    p.add_argument("--resource-log-every-s", type=float, default=5.0,
                   help="Emit lightweight CPU/RAM/VRAM and E2E evidence logs every N seconds")
    p.add_argument("--no-resource-log", dest="resource_log", action="store_false",
                   help="Disable CPU/RAM/VRAM resource logs")
    p.add_argument("--state-log", type=Path, default=None,
                   help="Optional plain-text log file for periodic inference state")
    p.add_argument("--dry-run", action="store_true",
                   help="Load checkpoint + normalizer and print resolved config only")
    p.set_defaults(
        pose_predict=False,
        wait_vinfo_forever=True,
        async_wrapper=False,
        resource_log=True,
    )
    return p.parse_args()


def _pick(mapping, key, default):
    if key in mapping and mapping[key] is not None:
        return mapping[key]
    return default


def resolve_checkpoint(args) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint.resolve()
    ckpt_dir = args.run_dir.resolve() / "checkpoints"
    candidates = []
    for path in ckpt_dir.glob("agent_*.pt"):
        try:
            step = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, path))
    if not candidates:
        raise SystemExit(f"no checkpoints found in {ckpt_dir}")
    return max(candidates, key=lambda item: item[0])[1].resolve()


def load_checkpoint(ckpt_path: Path, device: torch.device) -> dict:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    actor_keys = ckpt.get("actor", {})
    if not any(k.startswith("image_encoder.") for k in actor_keys):
        raise ValueError(
            f"{ckpt_path} does not look like a GT7 vision checkpoint "
            "(missing image_encoder.* actor keys)"
        )
    return ckpt


def load_actor_only(agent, ckpt: dict):
    actor_state = ckpt.get("actor", {})
    if not actor_state:
        raise ValueError("checkpoint missing actor state")
    snapshot = dict(ckpt.get("config_snapshot", {}) or {})
    ckpt_actor_proprio_dim = (
        None
        if snapshot.get("actor_proprio_dim", None) is None
        else int(snapshot["actor_proprio_dim"])
    )
    if ckpt_actor_proprio_dim is None and hasattr(agent, "_infer_ckpt_actor_proprio_dim"):
        ckpt_actor_proprio_dim = agent._infer_ckpt_actor_proprio_dim(ckpt)
    if hasattr(agent, "load_actor_state"):
        agent.load_actor_state(
            actor_state,
            ckpt_actor_proprio_dim=ckpt_actor_proprio_dim,
        )
    else:
        agent.actor.load_state_dict(actor_state)
    if hasattr(agent, "_global_step"):
        agent._global_step = int(ckpt.get("global_step", 0) or 0)


def build_runtime_config(ckpt: dict) -> tuple[GTSophyConfig, dict]:
    snapshot = dict(ckpt.get("config_snapshot", {}) or {})
    train_args = dict(ckpt.get("train_args", {}) or {})

    def g(key, default=None):
        return _pick(snapshot, key, _pick(train_args, key, default))

    cfg = GTSophyConfig(
        obs_dim=int(g("obs_dim", 573)),
        action_dim=int(g("action_dim", 2)),
        num_envs=1,
        max_steps=int(g("max_steps", 0) or 0),
        sim_fps=int(g("sim_fps", 10) or 10),
        num_quantiles=int(g("num_quantiles", 32)),
        gamma=float(g("gamma", 0.9896)),
        tau=float(g("tau", 0.005)),
        actor_lr=float(g("actor_lr", 2.5e-5)),
        critic_lr=float(g("critic_lr", 5.0e-5)),
        alpha_lr=float(g("alpha_lr", 2.5e-5)),
        alpha_auto=bool(g("alpha_auto", True)),
        alpha_fixed=float(g("alpha_fixed", 0.01)),
        alpha_min=float(g("alpha_min", 0.02)),
        alpha_init=(
            None if g("alpha_init", None) is None else float(g("alpha_init", 0.2))
        ),
        target_entropy=float(g("target_entropy", -2.0)),
        policy_freq=int(g("policy_freq", 2)),
        critic_grad_clip=float(g("critic_grad_clip", 0.0)),
        actor_grad_clip=float(g("actor_grad_clip", 0.0)),
        kappa=float(g("kappa", 1.0)),
        hidden_dim=int(g("hidden_dim", 2048)),
        num_hidden_layers=int(g("num_hidden_layers", 4)),
        weight_init=str(g("weight_init", "orthogonal")),
        critic_layernorm=bool(g("critic_layernorm", False)),
        actor_dropout=float(g("actor_dropout", 0.1)),
        social_branch_enabled=bool(g("social_branch_enabled", False)),
        social_base_obs_dim=int(g("social_base_obs_dim", 573)),
        social_obs_dim=int(g("social_obs_dim", 36)),
        social_hidden_dim=int(g("social_hidden_dim", 256)),
        social_num_layers=int(g("social_num_layers", 2)),
        hybrid_disable_actor_dropout=bool(g("hybrid_disable_actor_dropout", False)),
        use_delta_steer=bool(g("use_delta_steer", True)),
        delta_steer_scale=float(g("delta_steer_scale", 0.12)),
        delta_accel_scale=float(g("delta_accel_scale", 0.05)),
        free_steer=bool(g("free_steer", False)),
        steer_only=bool(g("steer_only", False)),
        terminate_on_collision=bool(g("terminate_on_collision", False)),
        terminate_on_off_track=bool(g("terminate_on_off_track", False)),
        terminate_on_wall_contact=bool(g("terminate_on_wall_contact", True)),
        terminate_on_impact=bool(g("terminate_on_impact", False)),
        terminate_on_hard_out_of_bounds=bool(g("terminate_on_hard_out_of_bounds", False)),
        off_track_jam_steps=int(g("off_track_jam_steps", 0) or 0),
        wall_contact_jam_steps=int(g("wall_contact_jam_steps", 0) or 0),
        stuck_speed_kmh=float(g("stuck_speed_kmh", 1.8)),
        stuck_steps=int(g("stuck_steps", 15) or 15),
        pos_stuck_dist=float(g("pos_stuck_dist", 2.0)),
        pos_stuck_steps=int(g("pos_stuck_steps", 0) or 0),
        no_progress_steps=int(g("no_progress_steps", 0) or 0),
        no_progress_threshold_m=float(g("no_progress_threshold_m", 2.0)),
        scenario_reset_on_any_done=bool(g("scenario_reset_on_any_done", False)),
        reward_reset_penalty=float(g("reward_reset_penalty", 12.0)),
    )
    cfg.image_feat_dim = int(g("image_feat_dim", 512))
    cfg.fused_dim = int(g("fused_dim", 512))
    cfg.gru_hidden_dim = int(g("gru_hidden_dim", 512))
    cfg.vision_encoder = str(g("vision_encoder", "small_cnn") or "small_cnn")
    cfg.vision_feature_input_dim = int(g("vision_feature_input_dim", 0) or 0)
    cfg.vision_image_feat_dim = int(
        g("vision_image_feat_dim", g("image_feat_dim", 512)) or 512
    )
    cfg.vision_proprio_hidden_dim = int(g("vision_proprio_hidden_dim", 128) or 128)
    cfg.vision_fusion_hidden_dim = int(g("vision_fusion_hidden_dim", 512) or 512)
    cfg.vision_gru_hidden_dim = int(
        g("vision_gru_hidden_dim", g("gru_hidden_dim", 512)) or 512
    )
    cfg.vision_freeze_encoder = bool(g("vision_freeze_encoder", False))

    vision_arch = str(g("vision_arch", "gt7_sophy")).strip().lower()
    if vision_arch == DINO_RECURRENT_ARCH:
        actor_proprio_dim = int(
            g("actor_proprio_dim", g("vision_actor_numeric_dim", DEPLOY_ACTOR_STATE_DIM))
        )
        actor_base_numeric_dim = int(
            g("vision_actor_base_numeric_dim", g("vision_actor_numeric_dim", actor_proprio_dim))
        )
        critic_obs_dim = int(
            g("critic_obs_dim", g("vision_critic_numeric_dim", g("obs_dim", 708)))
        )
        cfg.vision_feature_input_dim = int(g("vision_feature_input_dim", 768) or 768)
        cfg.vision_encoder = str(g("vision_encoder", "region_token") or "region_token")
    else:
        actor_proprio_dim = int(g("actor_proprio_dim", GT7_ACTOR_PROPRIO_DIM))
        actor_base_numeric_dim = int(
            g(
                "vision_actor_base_numeric_dim",
                g("vision_actor_numeric_dim", g("actor_proprio_dim", GT7_ACTOR_PROPRIO_DIM)),
            )
        )
        critic_obs_dim = int(g("critic_obs_dim", GT7_CRITIC_NUMERIC_DIM))

    meta = {
        "snapshot": snapshot,
        "train_args": train_args,
        "vision_arch": vision_arch,
        "vision_use_state_numeric": bool(g("vision_use_state_numeric", False)),
        "actor_proprio_dim": actor_proprio_dim,
        "actor_base_numeric_dim": actor_base_numeric_dim,
        "state_numeric_history_steps": int(g("vision_state_numeric_history_steps", 0) or 0),
        "critic_obs_dim": critic_obs_dim,
        "image_height": int(g("image_height", g("vision_image_height", 120))),
        "image_width": int(g("image_width", g("vision_image_width", 160))),
        "n_cameras": int(g("n_cameras", 1)),
        "center_crop": bool(g("vision_center_crop", False)),
        "max_speed_mps": float(g("vision_gt7_max_speed_mps", 30.0)),
        "future_seconds": float(g("vision_gt7_future_seconds", 6.0)),
        "min_spacing_m": float(g("vision_gt7_min_spacing_m", 0.5)),
        "max_spacing_m": float(g("vision_gt7_max_spacing_m", 4.0)),
        "min_horizon_m": float(g("vision_gt7_min_horizon_m", 50.0)),
        "vision_feature_input_dim": int(cfg.vision_feature_input_dim),
        "vision_encoder": str(cfg.vision_encoder),
        "region_token_checkpoint": str(g("vision_region_token_checkpoint", "") or ""),
        "region_token_dinov3_weights": str(
            g("vision_region_token_dinov3_weights", "") or ""
        ),
        "region_token_image_width": int(g("vision_region_token_image_width", 512) or 512),
        "region_token_image_height": int(g("vision_region_token_image_height", 384) or 384),
        "region_token_dtype": str(g("vision_region_token_dtype", "bfloat16") or "bfloat16"),
        "region_token_exists_gate_enabled": bool(
            g("vision_region_token_exists_gate_enabled", False)
        ),
        "region_token_exists_gate_mode": str(
            g("vision_region_token_exists_gate_mode", "none") or "none"
        ),
        "region_token_exists_gate_threshold": float(
            g("vision_region_token_exists_gate_threshold", 0.5) or 0.5
        ),
        "region_token_exists_gate_sharpness": float(
            g("vision_region_token_exists_gate_sharpness", 20.0) or 20.0
        ),
    }
    cfg.vision_actor_base_numeric_dim = int(meta["actor_base_numeric_dim"])
    cfg.vision_state_numeric_history_steps = int(meta["state_numeric_history_steps"])
    return cfg, meta


def _build_state_numeric_obs(
    feature_builder: FeatureBuilder,
    info: dict,
    actor_numeric_dim: int,
    step_count: int,
    max_steps: int,
):
    full_obs = _build_base_state_obs(
        feature_builder=feature_builder,
        info=info,
        step_count=step_count,
        max_steps=max_steps,
    )
    if actor_numeric_dim < MC7_DIRECT657_OBS_DIM:
        return np.ascontiguousarray(full_obs[:actor_numeric_dim], dtype=np.float32)

    # Legacy state-numeric variable path for old social657-style actors.
    # The DINOv3 deploy actor never uses this branch; it strips wheel/opponent
    # dimensions from the base ego/map state below.
    vinfo = _runtime_info_to_vinfo(info)
    progress = float(info.get("progress", 0.0))
    prev_steer, prev_accel = _runtime_prev_control(info)
    off_course = bool(info.get("is_off_course", False))
    wall_contact = bool(info.get("wall_contact", False))
    full_obs = feature_builder.build_multicar_mc7_direct657(
        vinfo,
        progress,
        int(step_count),
        int(max_steps),
        prev_steer=prev_steer,
        prev_accel=prev_accel,
        is_off_course=off_course,
        is_wall_contact=wall_contact,
        opponent_vinfos=[],
        ego_s_m=progress * feature_builder._geo.total_length,
        opp_s_ms=[],
        track_length=feature_builder._geo.total_length,
    )
    return np.ascontiguousarray(full_obs[:actor_numeric_dim], dtype=np.float32)


def _runtime_info_to_vinfo(info: dict) -> dict:
    vinfo = {
        "x": float(info.get("ego_x", 0.0)),
        "y": float(info.get("ego_y", 0.0)),
        "z": float(info.get("ego_z", 0.0)),
        "rot_x": float(info.get("roll_deg", 0.0)),
        "rot_y": float(info.get("pitch_deg", 0.0)),
        "rot_z": float(info.get("yaw_deg", 0.0)),
        "vx": float(info.get("vx", 0.0)),
        "vy": float(info.get("vy", 0.0)),
        "vz": float(info.get("vz", 0.0)),
        "accel_x": float(info.get("accel_x", 0.0)),
        "accel_y": float(info.get("accel_y", 0.0)),
        "accel_z": float(info.get("accel_z", 0.0)),
        "ang_vx": float(info.get("ang_vx", 0.0)),
        "ang_vy": float(info.get("ang_vy", 0.0)),
        "yaw_rate": float(info.get("yaw_rate", 0.0)),
        "slip_angle_fl": float(info.get("slip_angle_fl", 0.0)),
        "slip_angle_fr": float(info.get("slip_angle_fr", 0.0)),
        "slip_angle_rl": float(info.get("slip_angle_rl", 0.0)),
        "slip_angle_rr": float(info.get("slip_angle_rr", 0.0)),
        "slip_ratio_fl": float(info.get("slip_ratio_fl", 0.0)),
        "slip_ratio_fr": float(info.get("slip_ratio_fr", 0.0)),
        "slip_ratio_rl": float(info.get("slip_ratio_rl", 0.0)),
        "slip_ratio_rr": float(info.get("slip_ratio_rr", 0.0)),
    }
    return vinfo


def _runtime_prev_control(info: dict) -> tuple[float, float]:
    prev_control_source = str(info.get("numeric_prev_control_source", "vinfo"))
    if prev_control_source == "command":
        prev_steer = float(
            info.get("prev_command_steer", info.get("sim_steer", 0.0))
        )
        prev_accel = float(
            info.get(
                "prev_command_accel",
                float(info.get("throttle", 0.0)) - float(info.get("brake", 0.0)),
            )
        )
    else:
        prev_steer = float(info.get("sim_steer", 0.0))
        prev_accel = float(info.get("throttle", 0.0)) - float(info.get("brake", 0.0))
    return prev_steer, prev_accel


def _build_base_state_obs(
    *,
    feature_builder: FeatureBuilder,
    info: dict,
    step_count: int,
    max_steps: int,
) -> np.ndarray:
    """Build the base ego/map state vector before deploy-time stripping.

    With plain Vehicle Info, wheel-slip keys are absent and therefore zero.
    DINOv3 deploy actors still remove the per-wheel slip indices explicitly so
    a with-wheel suite cannot leak those privileged values into the actor.
    """
    vinfo = _runtime_info_to_vinfo(info)
    prev_steer, prev_accel = _runtime_prev_control(info)
    full_obs = feature_builder.build(
        vinfo,
        float(info.get("progress", 0.0)),
        int(step_count),
        int(max_steps),
        prev_steer=prev_steer,
        prev_accel=prev_accel,
        is_off_course=bool(info.get("is_off_course", False)),
        is_wall_contact=bool(info.get("wall_contact", False)),
    )
    return np.ascontiguousarray(full_obs[:OBS_DIM], dtype=np.float32)


def build_policy_inputs(
    *,
    adapter: GT7SophyVisionInputAdapter | None,
    feature_builder: FeatureBuilder | None,
    region_token_encoder,
    patch_heatmap_viewer: PatchHeatmapViewer | None = None,
    info: dict,
    image: np.ndarray,
    meta: dict,
    step_count: int,
    max_steps: int,
):
    if meta["vision_arch"] == DINO_RECURRENT_ARCH:
        if feature_builder is None:
            raise ValueError("DINOv3 recurrent inference requires feature_builder")
        if region_token_encoder is None:
            raise ValueError("DINOv3 recurrent inference requires RegionTokenEncoder")
        safe_image = (
            np.asarray(image)
            if image is not None
            else np.zeros(
                (
                    int(meta["region_token_image_height"]),
                    int(meta["region_token_image_width"]),
                    3,
                ),
                dtype=np.uint8,
            )
        )
        actor_chw = build_actor_image(
            safe_image,
            out_size=(
                int(meta["region_token_image_width"]),
                int(meta["region_token_image_height"]),
            ),
            center_crop=meta["center_crop"],
            image_uint8=True,
            n_cameras=1,
        )
        image_batch = torch.from_numpy(
            np.expand_dims(actor_chw, axis=0).astype(np.uint8, copy=False)
        )
        if patch_heatmap_viewer is not None and hasattr(
            region_token_encoder,
            "encode_u8_chw_debug",
        ):
            feature_batch, exists_prob, patch_prob = (
                region_token_encoder.encode_u8_chw_debug(
                    image_batch,
                    return_cpu=False,
                )
            )
            patch_heatmap_viewer.update(actor_chw, patch_prob[0], exists_prob)
        else:
            try:
                feature_batch, _exists_prob = region_token_encoder.encode_u8_chw(
                    image_batch,
                    return_cpu=False,
                )
            except TypeError:
                feature_batch, _exists_prob = region_token_encoder.encode_u8_chw(image_batch)
        base_obs = _build_base_state_obs(
            feature_builder=feature_builder,
            info=info or {},
            step_count=int(step_count),
            max_steps=int(max_steps),
        )
        actor_proprio = extract_deploy_actor_state_numeric(
            base_obs,
            dim=int(meta["actor_proprio_dim"]),
        )
        if torch.is_tensor(feature_batch):
            actor_proprio_batch = torch.from_numpy(
                np.expand_dims(actor_proprio.astype(np.float32, copy=False), axis=0)
            ).to(feature_batch.device, non_blocking=True)
            return feature_batch, actor_proprio_batch
        return (
            feature_batch.numpy().astype(np.float32, copy=False),
            np.expand_dims(actor_proprio.astype(np.float32, copy=False), axis=0),
        )

    use_state_numeric = bool(
        meta["vision_arch"] == "state_hybrid"
        or meta.get("vision_use_state_numeric", False)
    )
    if use_state_numeric:
        if feature_builder is None:
            raise ValueError("state-numeric vision inference requires feature_builder")
        actor_raw = _build_state_numeric_obs(
            feature_builder,
            info or {},
            actor_numeric_dim=int(
                meta.get("actor_base_numeric_dim", meta["actor_proprio_dim"])
            ),
            step_count=int(step_count),
            max_steps=int(max_steps),
        )
        safe_image = (
            np.asarray(image)
            if image is not None
            else np.zeros(
                (meta["image_height"], meta["image_width"], 3),
                dtype=np.uint8,
            )
        )
        inputs = build_state_vision_inputs(
            actor_raw,
            safe_image,
            actor_numeric_dim=int(meta["actor_proprio_dim"]),
            actor_base_numeric_dim=int(meta["actor_base_numeric_dim"]),
            critic_numeric_dim=int(
                meta.get("actor_base_numeric_dim", meta["actor_proprio_dim"])
            ),
            state_numeric_history_steps=int(meta.get("state_numeric_history_steps", 0) or 0),
            info=info or {},
            out_size=(meta["image_width"], meta["image_height"]),
            center_crop=meta["center_crop"],
            image_uint8=True,
        )
        actor_image = np.expand_dims(inputs["actor_image"], axis=0)
        actor_proprio = np.expand_dims(
            inputs["actor_proprio"].astype(np.float32, copy=False),
            axis=0,
        )
        return actor_image, actor_proprio

    if adapter is None:
        raise ValueError("gt7_sophy inference requires vision input adapter")
    actor_image = preprocess_actor_image(
        adapter._safe_image(image),
        out_size=adapter.out_size,
        center_crop=adapter.center_crop,
        as_uint8=adapter.image_uint8,
    )
    actor_raw = adapter._build_actor_proprio(info or {})
    if adapter.use_running_normalizer:
        actor_proprio = adapter.actor_normalizer.normalize(actor_raw)
    else:
        actor_proprio = np.asarray(actor_raw, dtype=np.float32)
    actor_image = np.expand_dims(actor_image, axis=0)
    actor_proprio = np.expand_dims(actor_proprio.astype(np.float32, copy=False), axis=0)
    return actor_image, actor_proprio


def derive_ports(args) -> dict:
    manual_base = int(args.manual_base) if args.manual_base is not None else int(args.veh_info_base) + 3
    transform_base = int(args.transform_base) if args.transform_base is not None else manual_base + 1
    return {
        "veh_info": int(args.veh_info_base),
        "camera": int(args.camera_base),
        "manual": manual_base,
        "transform": transform_base,
    }


def repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def apply_action(action, prev_steer, delta_steer_scale):
    raw_delta = float(np.clip(action[0], -1.0, 1.0))
    steer = np.clip(prev_steer + raw_delta * delta_steer_scale, -1.0, 1.0)

    accel_raw = float(np.clip(action[1], -1.0, 1.0))
    if accel_raw >= 0:
        # GT-Sophy realtime sample mapping: tb=0 still applies enough torque to
        # avoid idle/stuck after respawn.
        throttle = 0.3 + 0.7 * accel_raw
        brake = 0.0
    else:
        throttle = 0.0
        brake = -accel_raw

    return throttle, brake, float(steer), raw_delta, accel_raw


def normalize_policy_action(raw_action) -> np.ndarray:
    raw_action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
    if raw_action.shape[0] == 1:
        return np.array([raw_action[0], 0.0], dtype=np.float32)
    return raw_action[:2].astype(np.float32, copy=False)


def resolve_rate_plan(control_hz: int, policy_hz: float | None):
    control_hz = max(int(control_hz), 1)
    if policy_hz is None:
        policy_hz = float(control_hz)
    policy_hz = float(policy_hz)
    if policy_hz <= 0.0:
        raise ValueError("policy_hz must be > 0")
    if policy_hz > float(control_hz) + 1e-6:
        raise ValueError(
            f"policy_hz={policy_hz:g} cannot exceed control_hz={control_hz:g}"
        )
    ratio = float(control_hz) / policy_hz
    ticks_per_policy = max(1, int(round(ratio)))
    if abs(ratio - float(ticks_per_policy)) > 1e-3:
        raise ValueError(
            "control_hz / policy_hz must be close to an integer for wrapper mode; "
            f"got control_hz={control_hz:g}, policy_hz={policy_hz:g}"
        )
    return control_hz, policy_hz, ticks_per_policy


def camera_frame_signature(frame) -> tuple[int | None, float] | None:
    if frame is None:
        return None
    packet_id = None if frame.packet_id is None else int(frame.packet_id)
    return (packet_id, float(frame.received_at))


def append_camera_history(history, frame):
    if frame is None:
        return None
    signature = camera_frame_signature(frame)
    if signature is None:
        return None
    if history and camera_frame_signature(history[-1]) == signature:
        return None
    history.append(frame)
    return signature


def vehicle_packet_token(vinfo: dict | None):
    if vinfo is None:
        return None
    recv_mono_time = vinfo.get("recv_mono_time")
    if recv_mono_time is not None:
        return ("recv", float(recv_mono_time))
    sim_time_s = vinfo.get("sim_time_s")
    if sim_time_s is not None:
        return ("sim", float(sim_time_s))
    return (
        "pose",
        float(vinfo.get("x", 0.0)),
        float(vinfo.get("y", 0.0)),
        float(vinfo.get("steer_angle", 0.0)),
    )


def append_vehicle_history(history, vinfo: dict | None):
    if vinfo is None:
        return None
    token = vehicle_packet_token(vinfo)
    if token is None:
        return None
    if history and vehicle_packet_token(history[-1]) == token:
        return None
    history.append(vinfo)
    return token


def _angle_deg_wrap(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def _yaw_rate_deg_per_sec(raw_yaw_rate: float) -> float:
    """VehicleInfo angular rate is commonly radians/s, but some templates use deg/s."""
    yaw_rate = float(raw_yaw_rate)
    if abs(yaw_rate) <= 2.0 * math.pi:
        return math.degrees(yaw_rate)
    return yaw_rate


def prediction_horizon_sec(vinfo: dict, camera_frame, args) -> float:
    if not bool(args.pose_predict):
        return 0.0
    now_wall = time.time()
    vinfo_recv_wall_time = vinfo.get("recv_wall_time")
    vinfo_age = 0.0 if vinfo_recv_wall_time is None else max(
        0.0,
        now_wall - float(vinfo_recv_wall_time),
    )
    camera_age = 0.0 if camera_frame is None else max(
        0.0,
        now_wall - float(camera_frame.received_at),
    )
    if str(args.pose_predict_age_source) == "max_sensor":
        horizon = max(vinfo_age, camera_age)
    else:
        horizon = vinfo_age
    horizon += max(0.0, float(args.pose_predict_extra_sec))
    return float(np.clip(horizon, 0.0, max(0.0, float(args.pose_predict_max_sec))))


def predict_vinfo_pose(vinfo: dict, horizon_s: float) -> dict:
    horizon_s = max(0.0, float(horizon_s))
    if horizon_s <= 1e-6:
        return vinfo

    predicted = dict(vinfo)
    yaw_deg = float(vinfo.get("rot_z", 0.0))
    yaw_rad = math.radians(yaw_deg)
    vx_local = float(vinfo.get("vx", 0.0))
    vy_local = float(vinfo.get("vy", 0.0))

    # VehicleInfo vx/vy are local ego-frame speeds. Project them to world XY.
    cos_yaw = math.cos(yaw_rad)
    sin_yaw = math.sin(yaw_rad)
    vx_world = cos_yaw * vx_local - sin_yaw * vy_local
    vy_world = sin_yaw * vx_local + cos_yaw * vy_local
    predicted["x"] = float(vinfo.get("x", 0.0)) + vx_world * horizon_s
    predicted["y"] = float(vinfo.get("y", 0.0)) + vy_world * horizon_s

    yaw_rate_dps = _yaw_rate_deg_per_sec(float(vinfo.get("ang_vz", 0.0)))
    yaw_delta = float(np.clip(yaw_rate_dps * horizon_s, -12.0, 12.0))
    predicted["rot_z"] = _angle_deg_wrap(yaw_deg + yaw_delta)
    predicted["pose_prediction_sec"] = horizon_s
    predicted["pose_prediction_dx_m"] = vx_world * horizon_s
    predicted["pose_prediction_dy_m"] = vy_world * horizon_s
    predicted["pose_prediction_dyaw_deg"] = yaw_delta
    return predicted


def ingest_vehicle_history(
    vinfo_rx: VehicleInfoReceiver,
    *,
    entity_id: str,
    history,
    last_vinfo: dict | None,
    timeout: float = 0.0,
):
    vehicles = vinfo_rx.recv_latest(timeout=timeout)
    updated = False
    newest = last_vinfo
    for veh in vehicles:
        if entity_id and veh.get("id") != entity_id:
            continue
        newest = veh
        if append_vehicle_history(history, veh) is not None:
            updated = True
    return newest, updated


def ingest_camera_history(
    camera_rx: MultiCameraUdpReceiver,
    *,
    camera_port: int,
    history,
    last_frame,
):
    frame = camera_rx.get_latest_frame(camera_port)
    if frame is None:
        return last_frame, False
    signature = camera_frame_signature(frame)
    if signature is None:
        return last_frame, False
    if last_frame is not None and camera_frame_signature(last_frame) == signature:
        return last_frame, False
    append_camera_history(history, frame)
    return frame, True


def select_vinfo_aligned_to_camera(history, camera_frame, fallback_vinfo: dict | None):
    if not history:
        return fallback_vinfo
    if camera_frame is None:
        return history[-1]
    camera_recv_time = float(camera_frame.received_at)
    best = None
    best_key = None
    for veh in history:
        recv_wall_time = veh.get("recv_wall_time")
        if recv_wall_time is None:
            continue
        recv_wall_time = float(recv_wall_time)
        key = (
            abs(recv_wall_time - camera_recv_time),
            0 if recv_wall_time <= camera_recv_time else 1,
        )
        if best_key is None or key < best_key:
            best = veh
            best_key = key
    return best if best is not None else (history[-1] if history else fallback_vinfo)


def select_camera_aligned_to_vinfo(
    camera_history,
    vinfo: dict | None,
    fallback_frame,
    *,
    prev_camera_signature=None,
):
    min_camera_time = None
    if prev_camera_signature is not None:
        min_camera_time = float(prev_camera_signature[1])

    candidates = []
    for frame in camera_history:
        signature = camera_frame_signature(frame)
        if signature is None:
            continue
        if min_camera_time is not None and float(signature[1]) <= min_camera_time + 1e-6:
            continue
        candidates.append(frame)

    if not candidates and fallback_frame is not None:
        signature = camera_frame_signature(fallback_frame)
        if signature is not None and (
            min_camera_time is None or float(signature[1]) > min_camera_time + 1e-6
        ):
            candidates.append(fallback_frame)

    if not candidates:
        return None
    if vinfo is None:
        return candidates[-1]

    recv_wall_time = vinfo.get("recv_wall_time")
    if recv_wall_time is None:
        return candidates[-1]
    recv_wall_time = float(recv_wall_time)

    def _key(frame):
        frame_time = float(frame.received_at)
        return (
            abs(frame_time - recv_wall_time),
            0 if frame_time <= recv_wall_time else 1,
        )

    return min(candidates, key=_key)


def wait_for_next_camera_tick(
    *,
    camera_rx: MultiCameraUdpReceiver,
    camera_port: int,
    vinfo_rx: VehicleInfoReceiver,
    entity_id: str,
    vinfo_history,
    last_vinfo: dict | None,
    prev_camera_signature,
    min_control_at: float,
    timeout_s: float,
    camera_align_grace_sec: float,
    max_obs_skew_ms: float = 0.0,
):
    deadline = time.monotonic() + max(float(timeout_s), 0.2)
    latest_vinfo = last_vinfo
    max_obs_skew_sec = (
        None
        if float(max_obs_skew_ms) <= 0.0
        else float(max_obs_skew_ms) / 1000.0
    )

    def _aligned_enough(frame, vinfo):
        if max_obs_skew_sec is None:
            return True
        if frame is None or vinfo is None:
            return True
        recv_wall_time = vinfo.get("recv_wall_time")
        if recv_wall_time is None:
            return True
        return abs(float(frame.received_at) - float(recv_wall_time)) <= max_obs_skew_sec

    while time.monotonic() < deadline:
        latest_vinfo, _ = ingest_vehicle_history(
            vinfo_rx,
            entity_id=entity_id,
            history=vinfo_history,
            last_vinfo=latest_vinfo,
            timeout=0.0,
        )
        frame = camera_rx.get_latest_frame(camera_port)
        signature = camera_frame_signature(frame)
        now = time.monotonic()
        if (
            signature is not None
            and signature != prev_camera_signature
            and now >= float(min_control_at)
        ):
            align_tolerance = max(
                0.5 * float(camera_align_grace_sec),
                0.005,
            )
            grace_deadline = time.monotonic() + max(0.0, float(camera_align_grace_sec))
            while time.monotonic() < grace_deadline:
                latest_vinfo, _ = ingest_vehicle_history(
                    vinfo_rx,
                    entity_id=entity_id,
                    history=vinfo_history,
                    last_vinfo=latest_vinfo,
                    timeout=0.0,
                )
                candidate = select_vinfo_aligned_to_camera(
                    vinfo_history,
                    frame,
                    latest_vinfo,
                )
                candidate_recv = None if candidate is None else candidate.get("recv_wall_time")
                if candidate_recv is not None:
                    if (
                        abs(float(candidate_recv) - float(frame.received_at)) <= align_tolerance
                        and _aligned_enough(frame, candidate)
                    ):
                        break
                time.sleep(0.001)
            aligned_vinfo = select_vinfo_aligned_to_camera(
                vinfo_history,
                frame,
                latest_vinfo,
            )
            if not _aligned_enough(frame, aligned_vinfo):
                time.sleep(0.001)
                continue
            return frame, aligned_vinfo, signature, latest_vinfo

        sleep_t = max(0.001, min(0.01, float(min_control_at) - now))
        time.sleep(sleep_t)

    latest_vinfo, _ = ingest_vehicle_history(
        vinfo_rx,
        entity_id=entity_id,
        history=vinfo_history,
        last_vinfo=latest_vinfo,
        timeout=0.0,
    )
    frame = camera_rx.get_latest_frame(camera_port)
    signature = camera_frame_signature(frame)
    aligned_vinfo = select_vinfo_aligned_to_camera(vinfo_history, frame, latest_vinfo)
    return frame, aligned_vinfo, signature, latest_vinfo


def wait_for_next_paired_tick(
    *,
    camera_rx: MultiCameraUdpReceiver,
    camera_port: int,
    camera_history,
    last_camera_frame,
    vinfo_rx: VehicleInfoReceiver,
    entity_id: str,
    vinfo_history,
    last_vinfo: dict | None,
    prev_camera_signature,
    prev_vinfo_token,
    min_control_at: float,
    timeout_s: float,
    camera_align_grace_sec: float,
    max_obs_skew_ms: float = 0.0,
):
    deadline = time.monotonic() + max(float(timeout_s), 0.2)
    latest_vinfo = last_vinfo
    latest_camera_frame = last_camera_frame
    max_obs_skew_sec = (
        None
        if float(max_obs_skew_ms) <= 0.0
        else float(max_obs_skew_ms) / 1000.0
    )

    def _aligned_enough(frame, vinfo):
        if max_obs_skew_sec is None:
            return True
        skew = observation_skew_sec(frame, vinfo)
        if skew is None:
            return True
        return abs(float(skew)) <= max_obs_skew_sec

    while time.monotonic() < deadline:
        latest_vinfo, _ = ingest_vehicle_history(
            vinfo_rx,
            entity_id=entity_id,
            history=vinfo_history,
            last_vinfo=latest_vinfo,
            timeout=0.0,
        )
        latest_camera_frame, _ = ingest_camera_history(
            camera_rx,
            camera_port=camera_port,
            history=camera_history,
            last_frame=latest_camera_frame,
        )

        now = time.monotonic()
        if now < float(min_control_at):
            time.sleep(max(0.001, min(0.01, float(min_control_at) - now)))
            continue
        if latest_vinfo is None:
            time.sleep(0.001)
            continue

        vinfo_token = vehicle_packet_token(latest_vinfo)
        if vinfo_token is None or vinfo_token == prev_vinfo_token:
            time.sleep(0.001)
            continue

        selected_frame = select_camera_aligned_to_vinfo(
            camera_history,
            latest_vinfo,
            latest_camera_frame,
            prev_camera_signature=prev_camera_signature,
        )
        grace_deadline = time.monotonic() + max(0.0, float(camera_align_grace_sec))
        while (
            selected_frame is None
            or not _aligned_enough(selected_frame, latest_vinfo)
        ) and time.monotonic() < grace_deadline:
            latest_camera_frame, _ = ingest_camera_history(
                camera_rx,
                camera_port=camera_port,
                history=camera_history,
                last_frame=latest_camera_frame,
            )
            selected_frame = select_camera_aligned_to_vinfo(
                camera_history,
                latest_vinfo,
                latest_camera_frame,
                prev_camera_signature=prev_camera_signature,
            )
            if (
                selected_frame is None
                or not _aligned_enough(selected_frame, latest_vinfo)
            ):
                time.sleep(0.001)

        if selected_frame is not None and _aligned_enough(selected_frame, latest_vinfo):
            return (
                selected_frame,
                latest_vinfo,
                camera_frame_signature(selected_frame),
                latest_vinfo,
                latest_camera_frame,
            )

        time.sleep(0.001)

    latest_vinfo, _ = ingest_vehicle_history(
        vinfo_rx,
        entity_id=entity_id,
        history=vinfo_history,
        last_vinfo=latest_vinfo,
        timeout=0.0,
    )
    latest_camera_frame, _ = ingest_camera_history(
        camera_rx,
        camera_port=camera_port,
        history=camera_history,
        last_frame=latest_camera_frame,
    )
    selected_frame = select_camera_aligned_to_vinfo(
        camera_history,
        latest_vinfo,
        latest_camera_frame,
        prev_camera_signature=prev_camera_signature,
    )
    return (
        selected_frame,
        latest_vinfo,
        camera_frame_signature(selected_frame),
        latest_vinfo,
        latest_camera_frame,
    )


def interpolate_steer(
    start_steer: float,
    target_steer: float,
    *,
    step_idx: int,
    total_steps: int,
    mode: str,
) -> float:
    if total_steps <= 1 or mode == "hold":
        return float(np.clip(target_steer, -1.0, 1.0))
    alpha = float(step_idx + 1) / float(total_steps)
    steer = float(start_steer) + alpha * (float(target_steer) - float(start_steer))
    return float(np.clip(steer, -1.0, 1.0))


def shape_target_steer(
    target_steer: float,
    prev_target_steer: float | None,
    *,
    abs_limit: float,
    rate_limit: float,
) -> float:
    steer = float(target_steer)
    abs_limit = float(abs_limit)
    if 0.0 < abs_limit < 1.0:
        steer = float(np.clip(steer, -abs_limit, abs_limit))

    rate_limit = float(rate_limit)
    if rate_limit > 0.0 and prev_target_steer is not None:
        steer = float(np.clip(
            steer,
            float(prev_target_steer) - rate_limit,
            float(prev_target_steer) + rate_limit,
        ))

    return float(np.clip(steer, -1.0, 1.0))


def observation_skew_sec(camera_frame, vinfo: dict | None):
    if camera_frame is None or vinfo is None:
        return None
    recv_wall_time = vinfo.get("recv_wall_time")
    if recv_wall_time is None:
        return None
    return float(camera_frame.received_at) - float(recv_wall_time)


def _prime_manual_control(
    manual_tx: ManualControlSender,
    throttle: float,
    brake: float,
    repeats: int = 1,
    sleep_s: float = 0.05,
):
    for _ in range(max(1, int(repeats))):
        manual_tx.send(
            throttle=float(np.clip(throttle, 0.0, 1.0)),
            brake=float(np.clip(brake, 0.0, 1.0)),
            steering=0.0,
        )
        if sleep_s > 0:
            time.sleep(float(sleep_s))


def _wait_for_vehicle_with_prime(
    vinfo_rx: VehicleInfoReceiver,
    manual_tx: ManualControlSender,
    *,
    timeout_s: float,
    prime_throttle: float,
    prime_brake: float,
    emit,
    wait_forever: bool = False,
):
    """Wait for first VehicleInfo packet. If wait_forever, ignore timeout and
    keep listening; emit a heartbeat every 5s so the user knows we're alive."""
    started_at = time.monotonic()
    deadline = (
        started_at + max(float(timeout_s), 0.5)
        if not wait_forever else float("inf")
    )
    next_prime_at = 0.0
    last_heartbeat_at = started_at
    attempts = 0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_prime_at:
            _prime_manual_control(
                manual_tx,
                throttle=prime_throttle,
                brake=prime_brake,
                repeats=1,
                sleep_s=0.0,
            )
            attempts += 1
            next_prime_at = now + 0.2
        vinfo = recv_vehicle_latest(vinfo_rx, timeout=0.2)
        if vinfo is not None:
            if attempts > 0:
                emit(
                    f"[InferVisionRT] VehicleInfo received after priming attempts={attempts}"
                )
            return vinfo
        if wait_forever and now - last_heartbeat_at >= 5.0:
            emit(
                f"[InferVisionRT] still waiting for VehicleInfo... "
                f"({now - started_at:.1f}s, prime_attempts={attempts})"
            )
            last_heartbeat_at = now
    return None


def coords_at_progress(geo: TrackGeometry, progress: float,
                       lateral_offset_m: float = 0.0,
                       yaw_offset_deg: float = 0.0) -> dict:
    n = geo.num_centerline_points
    idx = int((float(progress) % 1.0) * n) % n
    pt = geo._centerline[idx]
    next_pt = geo._centerline[(idx + 1) % n]
    dx = float(next_pt[0] - pt[0])
    dy = float(next_pt[1] - pt[1])
    h = math.atan2(dy, dx)
    nx = -math.sin(h)
    ny = math.cos(h)
    cl_z = float(geo._centerline_3d[idx, 2]) if geo._centerline_3d is not None else 3.0
    return {
        "x": float(pt[0] + nx * float(lateral_offset_m)),
        "y": float(pt[1] + ny * float(lateral_offset_m)),
        "z": cl_z + 0.5,
        "h": h + math.radians(float(yaw_offset_deg)),
        "progress": float(progress % 1.0),
    }


def recv_vehicle(vinfo_rx: VehicleInfoReceiver, timeout: float = 0.2, entity_id: str = "Car_1"):
    return vinfo_rx.recv_single(timeout=timeout, entity_id=entity_id)


def recv_vehicle_latest(
    vinfo_rx: VehicleInfoReceiver,
    timeout: float = 0.2,
    entity_id: str = "Car_1",
):
    return vinfo_rx.recv_latest_single(timeout=timeout, entity_id=entity_id)


def load_spawn_slot(path: Path, slot_id: int) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    slots = data.get("slots", [])
    if not isinstance(slots, list):
        raise ValueError(f"spawn JSON has no slots array: {path}")
    for slot in slots:
        if int(slot.get("slot", -1)) == int(slot_id):
            return {
                "x": float(slot["x"]),
                "y": float(slot["y"]),
                "z": float(slot["z"]),
                "roll_deg": float(slot.get("roll", 0.0)),
                "pitch_deg": float(slot.get("pitch", 0.0)),
                "yaw_deg": float(slot.get("yaw", 0.0)),
                "label": f"{Path(path).name}:slot={int(slot_id)}",
            }
    raise ValueError(f"slot {slot_id} not found in {path}")


def resolve_spawn_pose(args, geo: TrackGeometry) -> dict | None:
    if args.spawn_pose_json is not None:
        if args.spawn_slot is None:
            raise ValueError("--spawn-slot is required with --spawn-pose-json")
        return load_spawn_slot(args.spawn_pose_json, int(args.spawn_slot))
    progress = args.spawn_progress
    if args.spawn_random_track:
        progress = random.random()
    if progress is None:
        return None
    return coords_at_progress(geo, float(progress) % 1.0)


def _finalize_send_metrics(
    started_at: float,
    send_count: int,
    sleep_total_s: float,
):
    total_ms = 1000.0 * (time.perf_counter() - float(started_at))
    sleep_ms = 1000.0 * float(sleep_total_s)
    return {
        "send_count": int(send_count),
        "sleep_ms": sleep_ms,
        "total_ms": total_ms,
        "active_ms": max(0.0, total_ms - sleep_ms),
    }


def send_command_with_resend(
    manual_tx: ManualControlSender,
    *,
    throttle: float,
    brake: float,
    steering: float,
    resend_hz: float,
    deadline: float,
):
    started_at = time.perf_counter()
    sleep_total_s = 0.0
    send_count = 1
    manual_tx.send(throttle=throttle, brake=brake, steering=steering)
    resend_hz = float(resend_hz)
    if resend_hz <= 0.0:
        remaining = float(deadline) - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)
            sleep_total_s += remaining
        return _finalize_send_metrics(started_at, send_count, sleep_total_s)

    resend_dt = 1.0 / resend_hz
    next_send_at = time.monotonic() + resend_dt
    while True:
        now = time.monotonic()
        if now >= float(deadline):
            return _finalize_send_metrics(started_at, send_count, sleep_total_s)
        if next_send_at > float(deadline):
            remaining = float(deadline) - now
            if remaining > 0.0:
                time.sleep(remaining)
                sleep_total_s += remaining
            return _finalize_send_metrics(started_at, send_count, sleep_total_s)
        sleep_t = next_send_at - now
        if sleep_t > 0.0:
            time.sleep(sleep_t)
            sleep_total_s += sleep_t
        manual_tx.send(throttle=throttle, brake=brake, steering=steering)
        send_count += 1
        next_send_at += resend_dt


def maybe_place_to_pose(
    *,
    target: dict | None,
    manual_tx: ManualControlSender,
    transform_tx: TransformControlSender,
    vinfo_rx: VehicleInfoReceiver,
    entity_id: str,
    emit,
    repeats: int,
    settle_sec: float,
    tolerance_m: float,
):
    if target is None:
        return None

    latest = None
    for _ in range(max(1, int(repeats))):
        manual_tx.send(throttle=0.0, brake=1.0, steering=0.0)
        transform_tx.send(
            x=float(target["x"]),
            y=float(target["y"]),
            z=float(target["z"]),
            rot_x=float(target.get("roll_deg", 0.0)),
            rot_y=float(target.get("pitch_deg", 0.0)),
            rot_z=float(
                target.get("yaw_deg", math.degrees(float(target.get("h", 0.0))))
            ),
            steer=0.0,
        )
        time.sleep(0.03)

    settle_deadline = time.monotonic() + max(0.05, float(settle_sec))
    while time.monotonic() < settle_deadline:
        manual_tx.send(throttle=0.0, brake=1.0, steering=0.0)
        candidate = recv_vehicle_latest(
            vinfo_rx,
            timeout=0.05,
            entity_id=str(entity_id),
        )
        if candidate is not None:
            latest = candidate
        time.sleep(0.01)

    label = str(target.get("label", "pose"))
    if latest is None:
        emit(f"[InferVisionRT] placement to {label} failed: no VehicleInfo")
        return None

    err = math.hypot(
        float(latest["x"]) - float(target["x"]),
        float(latest["y"]) - float(target["y"]),
    )
    if err > float(tolerance_m):
        emit(f"[InferVisionRT] placement to {label} drifted err={err:.2f}m")
    else:
        emit(f"[InferVisionRT] placed ego at {label} err={err:.2f}m")
    return latest


def progress_from_vinfo(geo: TrackGeometry, vinfo: dict, last_track_idx: int | None):
    x = float(vinfo["x"])
    y = float(vinfo["y"])
    if last_track_idx is None or geo._centerline_tree is None:
        progress = geo.get_track_progress(x, y)
        if geo._centerline_tree is None:
            return progress, 0
        _, idx = geo._centerline_tree.query([x, y])
        return progress, int(idx)
    progress, new_idx = geo.get_track_progress_sequential(x, y, int(last_track_idx), window=40)
    return progress, int(new_idx)


def build_runtime_info(
    *,
    vinfo: dict,
    actual_steer: float,
    prev_command_steer: float,
    prev_command_accel: float,
    steer_delta_history=None,
    accel_history=None,
    progress: float,
    total_progress: float,
    spawn_progress: float,
    lap_count: int,
    last_lap_time: float,
    min_wall: float,
    off_track: bool,
    heading_err: float,
    signed_offset: float,
    camera_frame,
    numeric_prev_control_source: str = "vinfo",
):
    vx = float(vinfo.get("vx", 0.0))
    vy = float(vinfo.get("vy", 0.0))
    vz = float(vinfo.get("vz", 0.0))
    speed_ms = math.sqrt(vx * vx + vy * vy)
    vinfo_recv_wall_time = vinfo.get("recv_wall_time")
    vinfo_recv_mono_time = vinfo.get("recv_mono_time")
    vinfo_age_sec = (
        None
        if vinfo_recv_wall_time is None
        else max(0.0, time.time() - float(vinfo_recv_wall_time))
    )
    camera_recv_wall_time = None if camera_frame is None else float(camera_frame.received_at)
    camera_age_sec = (
        None
        if camera_frame is None
        else max(0.0, time.time() - float(camera_frame.received_at))
    )
    obs_skew_sec = None
    if vinfo_recv_wall_time is not None and camera_recv_wall_time is not None:
        obs_skew_sec = float(camera_recv_wall_time) - float(vinfo_recv_wall_time)
    front_slip_abs = 0.5 * (
        abs(float(vinfo.get("slip_angle_fl", 0.0))) +
        abs(float(vinfo.get("slip_angle_fr", 0.0)))
    )
    rear_slip_abs = 0.5 * (
        abs(float(vinfo.get("slip_angle_rl", 0.0))) +
        abs(float(vinfo.get("slip_angle_rr", 0.0)))
    )
    return {
        "speed_kmh": speed_ms * 3.6,
        "progress": float(progress),
        "total_progress": float(total_progress),
        "spawn_progress": float(spawn_progress),
        "ego_x": float(vinfo["x"]),
        "ego_y": float(vinfo["y"]),
        "ego_z": float(vinfo.get("z", 0.0)),
        "roll_deg": float(vinfo.get("rot_x", 0.0)),
        "pitch_deg": float(vinfo.get("rot_y", 0.0)),
        "yaw_deg": float(vinfo.get("rot_z", 0.0)),
        "lap_count": int(lap_count),
        "last_lap_time": float(last_lap_time),
        "terminal_reason": "",
        "accel_x": float(vinfo.get("accel_x", 0.0)),
        "accel_y": float(vinfo.get("accel_y", 0.0)),
        "accel_z": float(vinfo.get("accel_z", 0.0)),
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "ang_vx": float(vinfo.get("ang_vx", 0.0)),
        "ang_vy": float(vinfo.get("ang_vy", 0.0)),
        "yaw_rate": float(vinfo.get("ang_vz", 0.0)),
        "slip_angle_fl": float(vinfo.get("slip_angle_fl", 0.0)),
        "slip_angle_fr": float(vinfo.get("slip_angle_fr", 0.0)),
        "slip_angle_rl": float(vinfo.get("slip_angle_rl", 0.0)),
        "slip_angle_rr": float(vinfo.get("slip_angle_rr", 0.0)),
        "slip_ratio_fl": float(vinfo.get("slip_ratio_fl", 0.0)),
        "slip_ratio_fr": float(vinfo.get("slip_ratio_fr", 0.0)),
        "slip_ratio_rl": float(vinfo.get("slip_ratio_rl", 0.0)),
        "slip_ratio_rr": float(vinfo.get("slip_ratio_rr", 0.0)),
        "sim_steer": float(actual_steer),
        "numeric_prev_control_source": str(numeric_prev_control_source),
        "prev_command_steer": float(prev_command_steer),
        "prev_command_accel": float(prev_command_accel),
        "steer_angle": float(vinfo.get("steer_angle", 0.0)),
        "throttle": float(vinfo.get("throttle", 0.0)),
        "brake": float(vinfo.get("brake", 0.0)),
        "vinfo_sim_time_s": float(vinfo.get("sim_time_s", 0.0)),
        "vinfo_recv_wall_time": (
            None if vinfo_recv_wall_time is None else float(vinfo_recv_wall_time)
        ),
        "vinfo_recv_mono_time": (
            None if vinfo_recv_mono_time is None else float(vinfo_recv_mono_time)
        ),
        "vinfo_age_sec": vinfo_age_sec,
        "steer_delta_hist": list(steer_delta_history or []),
        "accel_hist": list(accel_history or []),
        "front_slip_abs": front_slip_abs,
        "rear_slip_abs": rear_slip_abs,
        "rear_slip_ratio_max": max(
            abs(float(vinfo.get("slip_ratio_rl", 0.0))),
            abs(float(vinfo.get("slip_ratio_rr", 0.0))),
        ),
        "min_wall_dist": float(min_wall),
        "is_off_course": bool(off_track),
        "wall_contact": bool(min_wall < RewardComputer.WALL_CONTACT_DIST),
        "beta": math.atan2(vy, max(abs(vx), 0.01)),
        "signed_offset": float(signed_offset),
        "heading_err": float(heading_err),
        "camera_available": camera_frame is not None,
        "camera_port": None if camera_frame is None else int(camera_frame.port),
        "camera_packet_id": None if camera_frame is None else camera_frame.packet_id,
        "camera_shape": None if camera_frame is None else tuple(camera_frame.image_rgb.shape),
        "camera_recv_wall_time": camera_recv_wall_time,
        "camera_age_sec": camera_age_sec,
        "obs_skew_sec": obs_skew_sec,
    }


class AsyncPolicyWorker:
    """Single-slot policy worker for clock-driven wrapper inference.

    The main loop never waits for this worker. If the previous policy eval is
    still running at the next policy tick, that tick keeps the current command
    target and records a busy miss.
    """

    def __init__(
        self,
        *,
        adapter,
        feature_builder,
        region_token_encoder,
        patch_heatmap_viewer,
        agent,
        meta: dict,
        config: GTSophyConfig,
        deterministic: bool,
    ) -> None:
        self.adapter = adapter
        self.feature_builder = feature_builder
        self.region_token_encoder = region_token_encoder
        self.patch_heatmap_viewer = patch_heatmap_viewer
        self.agent = agent
        self.meta = meta
        self.config = config
        self.deterministic = bool(deterministic)
        self._requests: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._busy = False
        self._thread = threading.Thread(
            target=self._run,
            name="morai-policy-worker",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, request: dict) -> bool:
        with self._lock:
            if self._busy or not self._results.empty():
                return False
            self._busy = True
        self._requests.put(request)
        return True

    def drain_results(self) -> list[dict]:
        results = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                return results

    def close(self) -> None:
        self._stop.set()
        self._requests.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                request = self._requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                return
            try:
                input_started_at = time.perf_counter()
                actor_image, actor_proprio = build_policy_inputs(
                    adapter=self.adapter,
                    feature_builder=self.feature_builder,
                    region_token_encoder=self.region_token_encoder,
                    patch_heatmap_viewer=self.patch_heatmap_viewer,
                    info=request["info"],
                    image=request["image"],
                    meta=self.meta,
                    step_count=int(request["decision_step"]),
                    max_steps=self.config.max_steps,
                )
                input_ms = 1000.0 * (time.perf_counter() - input_started_at)
                forward_started_at = time.perf_counter()
                raw_action = self.agent.select_action_batch(
                    actor_image,
                    actor_proprio,
                    deterministic=self.deterministic,
                )[0]
                forward_ms = 1000.0 * (time.perf_counter() - forward_started_at)
                self._results.put(
                    {
                        "seq": int(request["seq"]),
                        "submit_step": int(request["submit_step"]),
                        "decision_step": int(request["decision_step"]),
                        "action": normalize_policy_action(raw_action),
                        "input_ms": input_ms,
                        "forward_ms": forward_ms,
                        "submitted_at": float(request["submitted_at"]),
                        "completed_at": time.perf_counter(),
                    }
                )
            except Exception as exc:
                self._results.put(
                    {
                        "seq": int(request.get("seq", -1)),
                        "submit_step": int(request.get("submit_step", -1)),
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            finally:
                with self._lock:
                    self._busy = False


def run(args):
    requested_device = args.device
    device = torch.device(requested_device if torch.cuda.is_available() else "cpu")
    state_log = args.state_log.resolve() if args.state_log is not None else None
    control_hz, policy_hz, ticks_per_policy = resolve_rate_plan(
        int(args.hz),
        args.policy_hz,
    )
    wrapper_enabled = ticks_per_policy > 1
    async_wrapper_enabled = bool(args.async_wrapper)
    if async_wrapper_enabled and not wrapper_enabled:
        raise ValueError("--async-wrapper requires --policy-hz lower than --hz")
    if async_wrapper_enabled and args.tick_source != "clock":
        raise ValueError("--async-wrapper currently supports --tick-source clock only")
    resend_hz = max(float(args.command_resend_hz), 0.0)
    perf_log_every = max(int(args.perf_log_every), 0)
    resource_logger = (
        ResourceUsageLogger(interval_s=float(args.resource_log_every_s), device=device)
        if bool(args.resource_log)
        else None
    )

    def emit(line: str):
        print(line, flush=True)
        if state_log is not None:
            with state_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def new_perf_window():
        return {
            "steps": 0,
            "eval_steps": 0,
            "hold_steps": 0,
            "model_eval_steps": 0,
            "async_submits": 0,
            "async_busy": 0,
            "async_errors": 0,
            "async_result_age_ms": 0.0,
            "camera_stale_policy_skips": 0,
            "camera_stale_brake_steps": 0,
            "wait_ms": 0.0,
            "input_ms": 0.0,
            "forward_ms": 0.0,
            "send_total_ms": 0.0,
            "send_sleep_ms": 0.0,
            "send_active_ms": 0.0,
            "send_calls": 0,
            "camera_frames": 0,
            "camera_packetized_frames": 0,
            "camera_missing_packet_ids": 0,
            "camera_nonmonotonic_packet_ids": 0,
            "vinfo_packets": 0,
            "vinfo_missing_ticks": 0,
            "vinfo_max_sim_dt_ms": 0.0,
            "speed_sum_kmh": 0.0,
            "speed_max_kmh": 0.0,
            "moving_steps": 0,
            "loop_ms": 0.0,
            "other_ms": 0.0,
            "loop_max_ms": 0.0,
        }

    def format_avg_ms(total_ms: float, count: int) -> str:
        if count <= 0:
            return "na"
        return f"{float(total_ms) / float(count):.2f}"

    if state_log is not None:
        state_log.parent.mkdir(parents=True, exist_ok=True)
        state_log.write_text("", encoding="utf-8")

    perf_window = new_perf_window()
    perf_window_started_at = time.perf_counter()

    ckpt_path = resolve_checkpoint(args)
    ckpt = load_checkpoint(ckpt_path, device)
    config, meta = build_runtime_config(ckpt)
    if int(meta["n_cameras"]) != 1:
        raise ValueError(
            f"variable-step vision runner currently supports n_cameras=1 only, got {meta['n_cameras']}"
        )
    if (
        meta["vision_arch"] == DINO_RECURRENT_ARCH
        and os.environ.get("MORAI_FEATURES_MODE", "").lower() != "ghost"
    ):
        raise ValueError(
            "vision_arch=dinov3_recurrent_hybrid requires "
            "MORAI_FEATURES_MODE=ghost so the 574 deploy actor state is built "
            "from the 582-dim ego/map layout"
        )

    ports = derive_ports(args)
    geo = TrackGeometry()

    if meta["vision_arch"] == "state_hybrid":
        agent = TeacherStateHybridVisionAgent(
            actor_proprio_dim=meta["actor_proprio_dim"],
            critic_obs_dim=meta["critic_obs_dim"],
            action_dim=config.action_dim,
            config=config,
            device=device,
            n_cameras=meta["n_cameras"],
            image_height=meta["image_height"],
            image_width=meta["image_width"],
        )
    elif meta["vision_arch"] == "state_recurrent_hybrid":
        agent = TeacherStateRecurrentHybridVisionAgent(
            actor_proprio_dim=meta["actor_proprio_dim"],
            critic_obs_dim=meta["critic_obs_dim"],
            action_dim=config.action_dim,
            config=config,
            device=device,
            n_cameras=meta["n_cameras"],
            image_height=meta["image_height"],
            image_width=meta["image_width"],
        )
    elif meta["vision_arch"] == DINO_RECURRENT_ARCH:
        agent = VisionQRSACAgent(
            actor_proprio_dim=meta["actor_proprio_dim"],
            critic_obs_dim=meta["critic_obs_dim"],
            action_dim=config.action_dim,
            config=config,
            device=device,
        )
    else:
        agent = GT7SophyVisionAgent(
            actor_proprio_dim=meta["actor_proprio_dim"],
            critic_obs_dim=meta["critic_obs_dim"],
            action_dim=config.action_dim,
            config=config,
            device=device,
            n_cameras=meta["n_cameras"],
            image_height=meta["image_height"],
            image_width=meta["image_width"],
        )
    load_actor_only(agent, ckpt)
    agent.actor.eval()

    adapter = None
    feature_builder = None
    region_token_encoder = None
    norm_loaded = False
    norm_path = None
    if meta["vision_arch"] == DINO_RECURRENT_ARCH:
        feature_builder = FeatureBuilder(geo)
        region_ckpt = str(meta.get("region_token_checkpoint", "")).strip()
        if not region_ckpt:
            raise ValueError(
                "vision_arch=dinov3_recurrent_hybrid checkpoint is missing "
                "vision_region_token_checkpoint"
            )
        region_ckpt_path = repo_path(region_ckpt)
        if not region_ckpt_path.exists():
            raise FileNotFoundError(
                f"region token checkpoint not found: {region_ckpt_path}"
            )
        weights_value = str(meta.get("region_token_dinov3_weights", "")).strip()
        weights_path = repo_path(weights_value) if weights_value else None
        if weights_path is not None and not weights_path.exists():
            raise FileNotFoundError(f"DINOv3 weights not found: {weights_path}")
        if not args.dry_run:
            from vision_bc.runtime.region_token_encoder import RegionTokenEncoder

            region_token_encoder = RegionTokenEncoder(
                region_ckpt_path,
                dinov3_weights=weights_path,
                image_width=int(meta["region_token_image_width"]),
                image_height=int(meta["region_token_image_height"]),
                device=device,
                dtype=str(meta["region_token_dtype"]),
                exists_gate_enabled=bool(meta.get("region_token_exists_gate_enabled", False)),
                exists_gate_mode=str(meta.get("region_token_exists_gate_mode", "none")),
                exists_gate_threshold=float(meta.get("region_token_exists_gate_threshold", 0.5)),
                exists_gate_sharpness=float(meta.get("region_token_exists_gate_sharpness", 20.0)),
            )
            if int(region_token_encoder.feature_dim) != int(meta["vision_feature_input_dim"]):
                raise ValueError(
                    "region token feature dim mismatch: "
                    f"{region_token_encoder.feature_dim} != "
                    f"{meta['vision_feature_input_dim']}"
                )
    elif (
        meta["vision_arch"] == "state_hybrid"
        or meta.get("vision_use_state_numeric", False)
    ):
        feature_builder = FeatureBuilder(geo)
    else:
        adapter = GT7SophyVisionInputAdapter(
            geometry=geo,
            out_size=(meta["image_width"], meta["image_height"]),
            center_crop=meta["center_crop"],
            image_uint8=True,
            max_speed_mps=meta["max_speed_mps"],
            future_seconds=meta["future_seconds"],
            min_spacing_m=meta["min_spacing_m"],
            max_spacing_m=meta["max_spacing_m"],
            min_horizon_m=meta["min_horizon_m"],
            use_running_normalizer=True,
        )
        norm_loaded = adapter.load_normalizers(str(ckpt_path))
        norm_path = normalizer_sidecar_path(str(ckpt_path))

    emit(f"[InferVisionRT] model={ckpt_path}")
    emit(f"[InferVisionRT] device={device} requested_device={requested_device}")
    emit(
        "[InferVisionRT] "
        f"host={args.host} "
        f"veh_info_port={ports['veh_info']} "
        f"camera_port={ports['camera']} "
        f"manual_port={ports['manual']} "
        f"transform_port={ports['transform']} "
        f"manual_steer_scale={args.manual_steer_scale:g} "
        f"command_resend_hz={resend_hz:g}"
    )
    emit(
        "[InferVisionRT] "
        f"actor_proprio_dim={meta['actor_proprio_dim']} "
        f"actor_base_dim={meta.get('actor_base_numeric_dim', meta['actor_proprio_dim'])} "
        f"history_steps={int(meta.get('state_numeric_history_steps', 0) or 0)} "
        f"critic_obs_dim={meta['critic_obs_dim']} "
        f"image={meta['image_width']}x{meta['image_height']} "
        f"center_crop={meta['center_crop']} "
        f"vision_arch={meta['vision_arch']} "
        f"vision_encoder={meta['vision_encoder']} "
        f"feature_dim={meta['vision_feature_input_dim']} "
        f"state_numeric={meta['vision_use_state_numeric']} "
        f"features_mode={os.environ.get('MORAI_FEATURES_MODE', '')} "
        f"control_hz={control_hz:g} "
        f"policy_hz={policy_hz:g} "
        f"ticks_per_policy={ticks_per_policy} "
        f"async_wrapper={async_wrapper_enabled} "
        f"tick_source={args.tick_source} "
        f"steer_interp={args.steer_interp if wrapper_enabled else 'off'} "
        f"target_steer_abs_limit={float(args.target_steer_abs_limit):g} "
        f"target_steer_rate_limit={float(args.target_steer_rate_limit):g} "
        f"numeric_prev_control_source={args.numeric_prev_control_source} "
        f"max_policy_camera_age_ms={float(args.max_policy_camera_age_ms):g} "
        f"stale_camera_brake_after_ms={float(args.stale_camera_brake_after_ms):g} "
        f"max_obs_skew_ms={float(args.max_obs_skew_ms):g} "
        f"pose_predict={bool(args.pose_predict)} "
        f"pose_predict_max_sec={float(args.pose_predict_max_sec):g} "
        f"pose_predict_age_source={args.pose_predict_age_source}"
    )
    emit(
        "[InferVisionRT] "
        f"normalizer={'n/a' if norm_path is None else ('loaded' if norm_loaded else 'missing')} "
        f"path={norm_path}"
    )
    emit(
        "[e2e] "
        "pipeline=camera_udp+vehicle_info_udp+map_geometry->policy_forward->manual_control_udp "
        "output=throttle/brake/steer "
        f"model={meta['vision_arch']} "
        f"encoder={meta['vision_encoder']} "
        f"device={device}"
    )
    if meta["vision_arch"] == DINO_RECURRENT_ARCH:
        emit(
            "[InferVisionRT] "
            f"region_token={meta['region_token_checkpoint']} "
            f"region_image={meta['region_token_image_width']}x{meta['region_token_image_height']} "
            f"region_dtype={meta['region_token_dtype']} "
            f"exists_gate={meta.get('region_token_exists_gate_mode', 'none')} "
            f"th={float(meta.get('region_token_exists_gate_threshold', 0.5)):.3f} "
            f"k={float(meta.get('region_token_exists_gate_sharpness', 20.0)):.3f}"
        )
    if int(args.patch_heatmap_port or 0) > 0 and meta["vision_arch"] != DINO_RECURRENT_ARCH:
        raise ValueError("--patch-heatmap-port requires vision_arch=dinov3_recurrent_hybrid")

    if args.dry_run:
        return

    patch_heatmap_viewer = None
    if int(args.patch_heatmap_port or 0) > 0:
        patch_heatmap_viewer = PatchHeatmapViewer(
            host=str(args.patch_heatmap_host),
            port=int(args.patch_heatmap_port),
            max_hz=float(args.patch_heatmap_hz),
            alpha=float(args.patch_heatmap_alpha),
            dot_threshold=float(args.patch_heatmap_dot_threshold),
            dot_radius=int(args.patch_heatmap_dot_radius),
            gate_mode=str(args.patch_heatmap_gate_mode),
            gate_threshold=float(args.patch_heatmap_gate_threshold),
            gate_sharpness=float(args.patch_heatmap_gate_sharpness),
        )
        patch_heatmap_viewer.start()
        emit(f"[InferVisionRT] patch heatmap viewer: {patch_heatmap_viewer.url}")

    vinfo_rx = VehicleInfoReceiver(port=ports["veh_info"])
    camera_rx = MultiCameraUdpReceiver(ports=[ports["camera"]])
    manual_tx = ManualControlSender(
        port=ports["manual"],
        host=args.host,
        steering_scale=args.manual_steer_scale,
    )
    transform_tx = TransformControlSender(port=ports["transform"], host=args.host)
    emit("[InferVisionRT] control_transport=udp_manual")
    reward_comp = RewardComputer(geo)
    dt = 1.0 / float(control_hz)
    policy_dt = 1.0 / float(policy_hz)
    reward_comp.reset(spawn_progress=0.0, dt=dt)
    if feature_builder is not None:
        feature_builder.reset(dt=policy_dt)
    actual_steer = 0.0
    last_track_idx = None
    last_vinfo = None
    last_image = None
    last_camera_frame = None
    last_camera_signature = None
    last_used_vinfo_token = None
    prev_xy = None
    spawn_progress = 0.0
    lap_count = 0
    last_lap_time = 0.0
    lap_start_wall_time = time.monotonic()
    t_start = time.monotonic()
    next_control_at = time.monotonic()
    entity_id = "Car_1"
    vinfo_history = deque(maxlen=64)
    camera_history = deque(maxlen=64)

    vinfo_rx.open()
    camera_rx.start()
    async_policy_worker = None
    emit("[InferVisionRT] waiting for VehicleInfo...")
    try:
        vinfo = _wait_for_vehicle_with_prime(
            vinfo_rx,
            manual_tx,
            timeout_s=max(float(args.camera_timeout), 10.0),
            prime_throttle=float(args.prime_throttle),
            prime_brake=float(args.prime_brake),
            emit=emit,
            wait_forever=bool(args.wait_vinfo_forever),
        )
        if vinfo is None:
            raise RuntimeError("timeout waiting for initial VehicleInfo")
        last_vinfo = vinfo
        append_vehicle_history(vinfo_history, vinfo)
        last_used_vinfo_token = vehicle_packet_token(vinfo)

        progress, last_track_idx = progress_from_vinfo(geo, vinfo, last_track_idx)
        spawn_progress = float(progress)
        reward_comp.reset(spawn_progress=spawn_progress, dt=dt)

        if float(args.camera_timeout) > 0.0:
            frames = camera_rx.wait_for_first_frames(
                timeout=float(args.camera_timeout),
                required_ports=[ports["camera"]],
            )
            if ports["camera"] in frames:
                last_camera_frame = frames[ports["camera"]]
                append_camera_history(camera_history, last_camera_frame)
                last_image = last_camera_frame.image_rgb
                last_camera_signature = camera_frame_signature(last_camera_frame)
                emit(
                    f"[InferVisionRT] first camera frame received pkt={frames[ports['camera']].packet_id}"
                )
            else:
                emit(
                    f"[InferVisionRT] camera timeout after {args.camera_timeout:.1f}s, using zeros until frames arrive"
                )

        placed_vinfo = maybe_place_to_pose(
            target=resolve_spawn_pose(args, geo),
            manual_tx=manual_tx,
            transform_tx=transform_tx,
            vinfo_rx=vinfo_rx,
            entity_id=entity_id,
            emit=emit,
            repeats=args.placement_repeats,
            settle_sec=args.placement_settle_sec,
            tolerance_m=args.placement_tolerance,
        )
        if placed_vinfo is not None:
            last_vinfo = placed_vinfo
            actual_steer = 0.0
            last_track_idx = None
            progress, last_track_idx = progress_from_vinfo(geo, placed_vinfo, last_track_idx)
            spawn_progress = float(progress)
            reward_comp.reset(spawn_progress=spawn_progress, dt=dt)
            lap_start_wall_time = time.monotonic()
        else:
            actual_steer = float(
                np.clip(float(vinfo.get("steer_angle", 0.0)), -1.0, 1.0)
            )

        if wrapper_enabled:
            emit(
                "[InferVisionRT] wrapper enabled "
                f"control_hz={control_hz:g} policy_hz={policy_hz:g} "
                f"ticks_per_policy={ticks_per_policy} steer_interp={args.steer_interp} "
                f"async={async_wrapper_enabled}"
            )

        step = 0
        decision_step = 0
        force_policy_step = False
        perf_last_camera_signature = last_camera_signature
        perf_last_camera_packet_id = (
            None if last_camera_frame is None else last_camera_frame.packet_id
        )
        perf_last_vinfo_token = last_used_vinfo_token
        perf_last_vinfo_sim_time = (
            None if last_vinfo is None else last_vinfo.get("sim_time_s")
        )
        sent_steer = float(actual_steer)
        prev_command_steer = float(actual_steer)
        prev_command_accel = 0.0
        policy_throttle = 0.0
        policy_brake = 1.0
        policy_target_steer = float(actual_steer)
        segment_start_steer = float(actual_steer)
        segment_tick = 0
        history_steps = int(meta.get("state_numeric_history_steps", 0) or 0)
        steer_delta_history = [0.0] * history_steps
        accel_history = [0.0] * history_steps
        last_model_forward_ms = None
        last_model_input_ms = None
        last_model_step = None

        def apply_policy_result(action) -> None:
            nonlocal policy_throttle
            nonlocal policy_brake
            nonlocal policy_target_steer
            nonlocal segment_start_steer
            nonlocal segment_tick
            nonlocal steer_delta_history
            nonlocal accel_history
            nonlocal prev_command_steer
            nonlocal prev_command_accel

            prev_target_steer = float(policy_target_steer)
            segment_start_steer = float(sent_steer)
            (
                policy_throttle,
                policy_brake,
                policy_target_steer,
                _raw_delta_cmd,
                accel_cmd_raw,
            ) = apply_action(
                action,
                actual_steer,
                config.delta_steer_scale,
            )
            policy_target_steer = shape_target_steer(
                policy_target_steer,
                prev_target_steer,
                abs_limit=float(args.target_steer_abs_limit),
                rate_limit=float(args.target_steer_rate_limit),
            )
            applied_delta_cmd = float(np.clip(
                (float(policy_target_steer) - float(actual_steer))
                / max(float(config.delta_steer_scale), 1e-6),
                -1.0,
                1.0,
            ))
            if history_steps > 0:
                steer_delta_history = (
                    [applied_delta_cmd] + steer_delta_history[: history_steps - 1]
                )
                accel_history = (
                    [float(np.clip(accel_cmd_raw, -1.0, 1.0))]
                    + accel_history[: history_steps - 1]
                )
            prev_command_steer = float(policy_target_steer)
            prev_command_accel = float(accel_cmd_raw)
            segment_tick = 0

        def camera_policy_is_stale(info: dict) -> tuple[bool, float | None]:
            limit_ms = float(args.max_policy_camera_age_ms)
            if limit_ms <= 0.0:
                return False, None
            camera_age_sec = info.get("camera_age_sec")
            if last_image is None or camera_age_sec is None:
                return True, None
            camera_age_ms = 1000.0 * float(camera_age_sec)
            return camera_age_ms > limit_ms, camera_age_ms

        def apply_stale_camera_failsafe(camera_age_ms: float | None) -> None:
            nonlocal policy_throttle
            nonlocal policy_brake
            nonlocal policy_target_steer
            nonlocal segment_start_steer
            nonlocal segment_tick
            nonlocal prev_command_steer
            nonlocal prev_command_accel

            brake_after_ms = float(args.stale_camera_brake_after_ms)
            if brake_after_ms <= 0.0:
                return
            if camera_age_ms is not None and camera_age_ms <= brake_after_ms:
                return
            policy_throttle = 0.0
            policy_brake = 1.0
            segment_start_steer = float(sent_steer)
            policy_target_steer = float(actual_steer)
            prev_command_steer = float(policy_target_steer)
            prev_command_accel = -1.0
            segment_tick = 0
            perf_window["camera_stale_brake_steps"] += 1

        if async_wrapper_enabled:
            async_policy_worker = AsyncPolicyWorker(
                adapter=adapter,
                feature_builder=feature_builder,
                region_token_encoder=region_token_encoder,
                patch_heatmap_viewer=patch_heatmap_viewer,
                agent=agent,
                meta=meta,
                config=config,
                deterministic=args.deterministic,
            )
            async_policy_worker.start()
            emit("[InferVisionRT] async policy worker started")

        async_request_seq = 0
        next_control_at = time.monotonic()
        while args.steps == 0 or step < args.steps:
            loop_started_at = time.perf_counter()
            wait_started_at = loop_started_at
            policy_step = force_policy_step or (step % ticks_per_policy == 0)
            if args.tick_source == "camera":
                if policy_step:
                    camera_frame, aligned_vinfo, next_camera_signature, last_vinfo = wait_for_next_camera_tick(
                        camera_rx=camera_rx,
                        camera_port=ports["camera"],
                        vinfo_rx=vinfo_rx,
                        entity_id=entity_id,
                        vinfo_history=vinfo_history,
                        last_vinfo=last_vinfo,
                        prev_camera_signature=last_camera_signature,
                        min_control_at=next_control_at,
                        timeout_s=max(0.5, dt * 4.0),
                        camera_align_grace_sec=float(args.camera_align_grace_sec),
                        max_obs_skew_ms=float(args.max_obs_skew_ms),
                    )
                    loop_start = time.monotonic()
                    if next_camera_signature is not None:
                        last_camera_signature = next_camera_signature
                    vinfo = aligned_vinfo
                    if vinfo is None:
                        if last_vinfo is None:
                            continue
                        vinfo = last_vinfo
                    if camera_frame is not None:
                        last_camera_frame = camera_frame
                        last_image = camera_frame.image_rgb
                else:
                    loop_start = time.monotonic()
                    last_vinfo, _ = ingest_vehicle_history(
                        vinfo_rx,
                        entity_id=entity_id,
                        history=vinfo_history,
                        last_vinfo=last_vinfo,
                        timeout=0.0,
                    )
                    if last_vinfo is None:
                        continue
                    vinfo = last_vinfo
                    last_camera_frame, _ = ingest_camera_history(
                        camera_rx,
                        camera_port=ports["camera"],
                        history=camera_history,
                        last_frame=last_camera_frame,
                    )
                    camera_frame = last_camera_frame
                    if camera_frame is not None:
                        last_image = camera_frame.image_rgb
            elif args.tick_source == "paired":
                if policy_step:
                    camera_frame, paired_vinfo, next_camera_signature, last_vinfo, last_camera_frame = wait_for_next_paired_tick(
                        camera_rx=camera_rx,
                        camera_port=ports["camera"],
                        camera_history=camera_history,
                        last_camera_frame=last_camera_frame,
                        vinfo_rx=vinfo_rx,
                        entity_id=entity_id,
                        vinfo_history=vinfo_history,
                        last_vinfo=last_vinfo,
                        prev_camera_signature=last_camera_signature,
                        prev_vinfo_token=last_used_vinfo_token,
                        min_control_at=next_control_at,
                        timeout_s=max(0.5, dt * 4.0),
                        camera_align_grace_sec=float(args.camera_align_grace_sec),
                    )
                    loop_start = time.monotonic()
                    if next_camera_signature is not None:
                        last_camera_signature = next_camera_signature
                    vinfo = paired_vinfo
                    if vinfo is None:
                        if last_vinfo is None:
                            continue
                        vinfo = last_vinfo
                    last_used_vinfo_token = vehicle_packet_token(vinfo)
                    if camera_frame is not None:
                        last_image = camera_frame.image_rgb
                else:
                    loop_start = time.monotonic()
                    last_vinfo, _ = ingest_vehicle_history(
                        vinfo_rx,
                        entity_id=entity_id,
                        history=vinfo_history,
                        last_vinfo=last_vinfo,
                        timeout=0.0,
                    )
                    if last_vinfo is None:
                        continue
                    vinfo = last_vinfo
                    last_camera_frame, _ = ingest_camera_history(
                        camera_rx,
                        camera_port=ports["camera"],
                        history=camera_history,
                        last_frame=last_camera_frame,
                    )
                    camera_frame = last_camera_frame
                    if camera_frame is not None:
                        last_image = camera_frame.image_rgb
            else:
                loop_start = time.monotonic()
                last_vinfo, _ = ingest_vehicle_history(
                    vinfo_rx,
                    entity_id=entity_id,
                    history=vinfo_history,
                    last_vinfo=last_vinfo,
                    timeout=min(0.2, dt),
                )
                if last_vinfo is None:
                    continue
                vinfo = last_vinfo
                last_camera_frame, _ = ingest_camera_history(
                    camera_rx,
                    camera_port=ports["camera"],
                    history=camera_history,
                    last_frame=last_camera_frame,
                )
                camera_frame = last_camera_frame
                if camera_frame is not None:
                    last_camera_signature = camera_frame_signature(camera_frame)
                    last_image = camera_frame.image_rgb
            wait_ms = 1000.0 * (time.perf_counter() - wait_started_at)
            input_ms = 0.0
            forward_ms = 0.0
            send_metrics = {
                "send_count": 0,
                "sleep_ms": 0.0,
                "total_ms": 0.0,
                "active_ms": 0.0,
            }
            current_camera_signature = camera_frame_signature(camera_frame)
            if (
                current_camera_signature is not None
                and current_camera_signature != perf_last_camera_signature
            ):
                perf_window["camera_frames"] += 1
                current_camera_packet_id = (
                    None if camera_frame is None else camera_frame.packet_id
                )
                if current_camera_packet_id is not None:
                    perf_window["camera_packetized_frames"] += 1
                    if perf_last_camera_packet_id is not None:
                        packet_delta = int(current_camera_packet_id) - int(perf_last_camera_packet_id)
                        if packet_delta > 1:
                            perf_window["camera_missing_packet_ids"] += packet_delta - 1
                        elif packet_delta <= 0:
                            perf_window["camera_nonmonotonic_packet_ids"] += 1
                    perf_last_camera_packet_id = int(current_camera_packet_id)
                perf_last_camera_signature = current_camera_signature
            current_vinfo_token = vehicle_packet_token(vinfo)
            if current_vinfo_token is not None and current_vinfo_token != perf_last_vinfo_token:
                perf_window["vinfo_packets"] += 1
                current_vinfo_sim_time = vinfo.get("sim_time_s")
                if current_vinfo_sim_time is not None:
                    current_vinfo_sim_time = float(current_vinfo_sim_time)
                    if perf_last_vinfo_sim_time is not None:
                        sim_dt = current_vinfo_sim_time - float(perf_last_vinfo_sim_time)
                        if sim_dt > 0.0:
                            perf_window["vinfo_max_sim_dt_ms"] = max(
                                float(perf_window["vinfo_max_sim_dt_ms"]),
                                1000.0 * sim_dt,
                            )
                            expected_vinfo_dt = 1.0 / max(float(control_hz), 1e-6)
                            if sim_dt > expected_vinfo_dt * 1.5:
                                perf_window["vinfo_missing_ticks"] += max(
                                    0,
                                    int(round(sim_dt / expected_vinfo_dt)) - 1,
                                )
                    perf_last_vinfo_sim_time = current_vinfo_sim_time
            perf_last_vinfo_token = current_vinfo_token
            model_eval = False

            append_vehicle_history(vinfo_history, vinfo)
            if camera_frame is not None:
                append_camera_history(camera_history, camera_frame)

            progress, last_track_idx = progress_from_vinfo(geo, vinfo, last_track_idx)
            actual_steer = float(
                np.clip(float(vinfo.get("steer_angle", 0.0)), -1.0, 1.0)
            )

            x = float(vinfo["x"])
            y = float(vinfo["y"])
            yaw_deg = float(vinfo.get("rot_z", 0.0))
            vx = float(vinfo.get("vx", 0.0))
            vy = float(vinfo.get("vy", 0.0))
            speed_ms = math.sqrt(vx * vx + vy * vy)
            speed_kmh = speed_ms * 3.6
            perf_window["speed_sum_kmh"] += speed_kmh
            perf_window["speed_max_kmh"] = max(
                float(perf_window["speed_max_kmh"]),
                speed_kmh,
            )
            perf_window["moving_steps"] += int(speed_kmh >= 5.0)

            if prev_xy is None:
                min_wall = geo.get_wall_sdf(x, y, yaw_deg)
            else:
                min_wall = geo.get_wall_sdf_swept(prev_xy[0], prev_xy[1], x, y, yaw_deg)
            prev_xy = (x, y)
            off_track = bool(geo.is_off_course(x, y))
            heading_err = float(geo.get_heading_error(x, y, yaw_deg))
            signed_offset = float(geo.get_signed_lateral_offset(x, y))
            tyre_slip_angles = [
                float(vinfo.get("slip_angle_fl", 0.0)),
                float(vinfo.get("slip_angle_fr", 0.0)),
                float(vinfo.get("slip_angle_rl", 0.0)),
                float(vinfo.get("slip_angle_rr", 0.0)),
            ]
            tyre_slip_ratios = [
                float(vinfo.get("slip_ratio_fl", 0.0)),
                float(vinfo.get("slip_ratio_fr", 0.0)),
                float(vinfo.get("slip_ratio_rl", 0.0)),
                float(vinfo.get("slip_ratio_rr", 0.0)),
            ]
            reward, _reward_info = reward_comp.compute(
                x=x,
                y=y,
                speed_kmh=speed_kmh,
                progress=progress,
                is_off_course=off_track,
                slip_angle=math.atan2(vy, max(abs(vx), 0.01)),
                steer=actual_steer,
                yaw_deg=yaw_deg,
                min_wall=min_wall,
                tyre_slip_angles=tyre_slip_angles,
                tyre_slip_ratios=tyre_slip_ratios,
            )

            if reward_comp.lap_count > lap_count:
                now = time.monotonic()
                last_lap_time = now - lap_start_wall_time
                lap_start_wall_time = now
                lap_count = reward_comp.lap_count
                emit(f"*** LAP {lap_count} complete: {last_lap_time:.2f}s ***")
                if int(args.stop_after_laps or 0) > 0 and lap_count >= int(args.stop_after_laps):
                    _prime_manual_control(manual_tx, throttle=0.0, brake=1.0, repeats=6)
                    emit(f"[InferVisionRT] stop_after_laps reached: {lap_count}")
                    break

            pose_predict_sec = prediction_horizon_sec(vinfo, camera_frame, args)
            model_vinfo = predict_vinfo_pose(vinfo, pose_predict_sec)
            model_x = float(model_vinfo["x"])
            model_y = float(model_vinfo["y"])
            model_yaw_deg = float(model_vinfo.get("rot_z", 0.0))
            model_progress, _model_track_idx = progress_from_vinfo(
                geo,
                model_vinfo,
                last_track_idx,
            )
            model_min_wall = geo.get_wall_sdf(model_x, model_y, model_yaw_deg)
            model_off_track = bool(geo.is_off_course(model_x, model_y))
            model_heading_err = float(geo.get_heading_error(model_x, model_y, model_yaw_deg))
            model_signed_offset = float(geo.get_signed_lateral_offset(model_x, model_y))

            info = build_runtime_info(
                vinfo=model_vinfo,
                actual_steer=actual_steer,
                prev_command_steer=prev_command_steer,
                prev_command_accel=prev_command_accel,
                steer_delta_history=steer_delta_history,
                accel_history=accel_history,
                progress=model_progress,
                total_progress=reward_comp.total_progress,
                spawn_progress=spawn_progress,
                lap_count=lap_count,
                last_lap_time=last_lap_time,
                min_wall=model_min_wall,
                off_track=model_off_track,
                heading_err=model_heading_err,
                signed_offset=model_signed_offset,
                camera_frame=camera_frame,
                numeric_prev_control_source=args.numeric_prev_control_source,
            )
            info["raw_ego_x"] = x
            info["raw_ego_y"] = y
            info["raw_yaw_deg"] = yaw_deg
            info["raw_progress"] = float(progress)
            info["route_label"] = (
                "pit" if geo._point_in_pitin_route(model_x, model_y) else "main"
            )
            info["pose_predict_sec"] = pose_predict_sec
            info["pose_predict_dx_m"] = float(model_vinfo.get("pose_prediction_dx_m", 0.0))
            info["pose_predict_dy_m"] = float(model_vinfo.get("pose_prediction_dy_m", 0.0))
            info["pose_predict_dyaw_deg"] = float(
                model_vinfo.get("pose_prediction_dyaw_deg", 0.0)
            )
            policy_camera_stale, policy_camera_age_ms = camera_policy_is_stale(info)

            if async_policy_worker is not None:
                for result in async_policy_worker.drain_results():
                    if result.get("error"):
                        perf_window["async_errors"] += 1
                        raise RuntimeError(
                            "async policy worker failed: "
                            f"{result['error']}\n{result.get('traceback', '')}"
                        )
                    input_ms += float(result.get("input_ms", 0.0))
                    forward_ms += float(result.get("forward_ms", 0.0))
                    perf_window["async_result_age_ms"] += (
                        1000.0
                        * max(
                            0.0,
                            time.perf_counter() - float(result.get("submitted_at", 0.0)),
                        )
                    )
                    apply_policy_result(result["action"])
                    model_eval = True

                if policy_step:
                    if policy_camera_stale:
                        perf_window["camera_stale_policy_skips"] += 1
                        apply_stale_camera_failsafe(policy_camera_age_ms)
                    else:
                        submitted = async_policy_worker.submit(
                            {
                                "seq": async_request_seq,
                                "submit_step": step,
                                "decision_step": decision_step,
                                "info": dict(info),
                                "image": last_image,
                                "submitted_at": time.perf_counter(),
                            }
                        )
                        if submitted:
                            async_request_seq += 1
                            decision_step += 1
                            force_policy_step = False
                            perf_window["async_submits"] += 1
                        else:
                            perf_window["async_busy"] += 1
            else:
                if policy_step and policy_camera_stale:
                    perf_window["camera_stale_policy_skips"] += 1
                    apply_stale_camera_failsafe(policy_camera_age_ms)
                    action = None
                elif policy_step:
                    input_started_at = time.perf_counter()
                    actor_image, actor_proprio = build_policy_inputs(
                        adapter=adapter,
                        feature_builder=feature_builder,
                        region_token_encoder=region_token_encoder,
                        patch_heatmap_viewer=patch_heatmap_viewer,
                        info=info,
                        image=last_image,
                        meta=meta,
                        step_count=decision_step,
                        max_steps=config.max_steps,
                    )
                    input_ms = 1000.0 * (time.perf_counter() - input_started_at)
                    forward_started_at = time.perf_counter()
                    raw_action = agent.select_action_batch(
                        actor_image,
                        actor_proprio,
                        deterministic=args.deterministic,
                    )[0]
                    forward_ms = 1000.0 * (time.perf_counter() - forward_started_at)
                    action = normalize_policy_action(raw_action)
                    model_eval = True

                if policy_step and action is not None:
                    force_policy_step = False
                    apply_policy_result(action)
                    decision_step += 1

            send_steer = interpolate_steer(
                segment_start_steer,
                policy_target_steer,
                step_idx=segment_tick,
                total_steps=ticks_per_policy,
                mode=args.steer_interp,
            )
            tick_deadline = (
                next_control_at + dt
                if args.tick_source == "clock"
                else loop_start + dt
            )
            if args.tick_source == "clock" and tick_deadline <= time.monotonic():
                tick_deadline = time.monotonic()
            event_driven_tick = args.tick_source in ("camera", "paired")
            # Without a wrapper, each event-driven tick already waits for fresh
            # sensors, so sleeping here would double-count pacing. With a wrapper
            # (e.g. 30Hz control / 10Hz policy), only policy ticks wait for a fresh
            # pair; hold ticks must still sleep to preserve the higher control rate.
            send_deadline = (
                loop_start
                if event_driven_tick and not wrapper_enabled
                else tick_deadline
            )
            resend_hz_this_step = (
                0.0 if event_driven_tick and not wrapper_enabled else resend_hz
            )
            send_metrics = send_command_with_resend(
                throttle=policy_throttle,
                brake=policy_brake,
                steering=send_steer,
                manual_tx=manual_tx,
                resend_hz=resend_hz_this_step,
                deadline=send_deadline,
            )
            if args.tick_source == "clock" or event_driven_tick:
                next_control_at = tick_deadline
            sent_steer = float(send_steer)
            segment_tick = min(segment_tick + 1, ticks_per_policy)
            steer_tracking_err = float(send_steer) - float(actual_steer)
            loop_ms = 1000.0 * (time.perf_counter() - loop_started_at)
            other_ms = max(
                0.0,
                loop_ms
                - wait_ms
                - input_ms
                - forward_ms
                - float(send_metrics["total_ms"]),
            )
            perf_window["steps"] += 1
            perf_window["eval_steps"] += int(policy_step)
            perf_window["hold_steps"] += int(not policy_step)
            perf_window["model_eval_steps"] += int(model_eval)
            perf_window["wait_ms"] += wait_ms
            perf_window["input_ms"] += input_ms
            perf_window["forward_ms"] += forward_ms
            perf_window["send_total_ms"] += float(send_metrics["total_ms"])
            perf_window["send_sleep_ms"] += float(send_metrics["sleep_ms"])
            perf_window["send_active_ms"] += float(send_metrics["active_ms"])
            perf_window["send_calls"] += int(send_metrics["send_count"])
            perf_window["loop_ms"] += loop_ms
            perf_window["other_ms"] += other_ms
            perf_window["loop_max_ms"] = max(
                float(perf_window["loop_max_ms"]),
                loop_ms,
            )
            if model_eval:
                last_model_forward_ms = float(forward_ms)
                last_model_input_ms = float(input_ms)
                last_model_step = int(step)

            if step % max(int(args.log_every), 1) == 0:
                wall_t = time.monotonic() - t_start
                log_epoch = time.time()
                vinfo_age_sec = info.get("vinfo_age_sec")
                camera_age_sec = info.get("camera_age_sec")
                obs_skew_sec = info.get("obs_skew_sec")
                vinfo_age_ms = (
                    "na" if vinfo_age_sec is None else f"{1000.0 * float(vinfo_age_sec):.0f}"
                )
                camera_age_ms = (
                    "na" if camera_age_sec is None else f"{1000.0 * float(camera_age_sec):.0f}"
                )
                obs_skew_ms = (
                    "na" if obs_skew_sec is None else f"{1000.0 * float(obs_skew_sec):+.0f}"
                )
                pose_predict_ms = 1000.0 * float(info.get("pose_predict_sec", 0.0) or 0.0)
                vinfo_sim_t = info.get("vinfo_sim_time_s")
                emit(
                    "[step="
                    f"{step} t={wall_t:.1f}s] "
                    f"epoch={log_epoch:.3f} "
                    f"speed={speed_kmh:5.1f}km/h "
                    f"progress={float(progress):.3f} "
                    f"total={float(reward_comp.total_progress):.3f} "
                    f"lap_count={lap_count} "
                    f"lap_time={last_lap_time:.2f}s "
                    f"reward={float(reward):+.3f} "
                    f"route={info.get('route_label', 'na')} "
                    f"wall={float(info.get('min_wall_dist', 0.0)):.2f}m "
                    f"offset={float(info.get('signed_offset', 0.0)):+.2f}m "
                    f"cam={'yes' if last_image is not None else 'no'} "
                    f"pkt={info.get('camera_packet_id', None)} "
                    f"vinfo_t={float(vinfo_sim_t):.3f} "
                    f"v_age={vinfo_age_ms}ms "
                    f"cam_age={camera_age_ms}ms "
                    f"obs_skew={obs_skew_ms}ms "
                    f"pred={pose_predict_ms:.0f}ms "
                    f"mode={'eval' if policy_step else 'hold'} "
                    f"cmd_thr={policy_throttle:.3f} "
                    f"cmd_brk={policy_brake:.3f} "
                    f"sim_thr={float(info.get('throttle', 0.0)):.3f} "
                    f"sim_brk={float(info.get('brake', 0.0)):.3f} "
                    f"cmd_steer={send_steer:+.3f} "
                    f"sim_steer={actual_steer:+.3f} "
                    f"steer_err={steer_tracking_err:+.3f} "
                )

            if resource_logger is not None:
                before_emit = resource_logger.last_emit
                resource_logger.maybe_emit(emit, step=step)
                if resource_logger.last_emit != before_emit:
                    last_forward = "na" if last_model_forward_ms is None else f"{last_model_forward_ms:.2f}"
                    last_input = "na" if last_model_input_ms is None else f"{last_model_input_ms:.2f}"
                    last_step = "na" if last_model_step is None else str(last_model_step)
                    emit(
                        "[e2e "
                        f"step={step}] "
                        f"input_camera={'yes' if last_image is not None else 'no'} "
                        "input_vinfo=yes "
                        "input_map=yes "
                        f"policy_phase={'eval' if policy_step else 'hold'} "
                        f"model_forward={'yes' if model_eval else 'held'} "
                        f"last_model_step={last_step} "
                        f"input_ms={last_input} "
                        f"forward_ms={last_forward} "
                        f"output_thr={policy_throttle:.3f} "
                        f"output_brk={policy_brake:.3f} "
                        f"output_steer={send_steer:+.3f} "
                        "sent=yes transport=udp_manual"
                    )

            if perf_log_every > 0 and perf_window["steps"] >= perf_log_every:
                window_elapsed_s = max(
                    time.perf_counter() - perf_window_started_at,
                    1e-6,
                )
                eff_step_hz = float(perf_window["steps"]) / window_elapsed_s
                eff_eval_hz = float(perf_window["eval_steps"]) / window_elapsed_s
                eff_model_hz = float(perf_window["model_eval_steps"]) / window_elapsed_s
                eff_camera_hz = float(perf_window["camera_frames"]) / window_elapsed_s
                eff_vinfo_hz = float(perf_window["vinfo_packets"]) / window_elapsed_s
                speed_avg_kmh = (
                    float(perf_window["speed_sum_kmh"]) / float(perf_window["steps"])
                    if perf_window["steps"] > 0
                    else 0.0
                )
                moving_pct = (
                    100.0 * float(perf_window["moving_steps"]) / float(perf_window["steps"])
                    if perf_window["steps"] > 0
                    else 0.0
                )
                emit(
                    "[perf "
                    f"step={step}] "
                    f"step_hz={eff_step_hz:.2f} "
                    f"eval_hz={eff_eval_hz:.2f} "
                    f"model_hz={eff_model_hz:.2f} "
                    f"camera_hz={eff_camera_hz:.2f} "
                    f"vinfo_hz={eff_vinfo_hz:.2f} "
                    f"camera_pkt_gap={perf_window['camera_missing_packet_ids']} "
                    f"camera_pkt_nonmono={perf_window['camera_nonmonotonic_packet_ids']} "
                    f"vinfo_gap={perf_window['vinfo_missing_ticks']} "
                    f"vinfo_sim_dt_max={float(perf_window['vinfo_max_sim_dt_ms']):.1f}ms "
                    f"speed_avg={speed_avg_kmh:.1f}km/h "
                    f"speed_max={float(perf_window['speed_max_kmh']):.1f}km/h "
                    f"moving={moving_pct:.0f}% "
                    f"wait_avg={format_avg_ms(perf_window['wait_ms'], perf_window['steps'])}ms "
                    f"input_eval_avg={format_avg_ms(perf_window['input_ms'], perf_window['model_eval_steps'])}ms "
                    f"forward_eval_avg={format_avg_ms(perf_window['forward_ms'], perf_window['model_eval_steps'])}ms "
                    f"send_total_avg={format_avg_ms(perf_window['send_total_ms'], perf_window['steps'])}ms "
                    f"send_sleep_avg={format_avg_ms(perf_window['send_sleep_ms'], perf_window['steps'])}ms "
                    f"send_active_avg={format_avg_ms(perf_window['send_active_ms'], perf_window['steps'])}ms "
                    f"send_calls_avg={float(perf_window['send_calls']) / float(perf_window['steps']):.2f} "
                    f"loop_avg={format_avg_ms(perf_window['loop_ms'], perf_window['steps'])}ms "
                    f"loop_max={float(perf_window['loop_max_ms']):.2f}ms "
                    f"other_avg={format_avg_ms(perf_window['other_ms'], perf_window['steps'])}ms "
                    f"eval={perf_window['eval_steps']} "
                    f"hold={perf_window['hold_steps']} "
                    f"async_submit={perf_window['async_submits']} "
                    f"async_busy={perf_window['async_busy']} "
                    f"async_age_avg={format_avg_ms(perf_window['async_result_age_ms'], perf_window['model_eval_steps'])}ms "
                    f"camera_stale_skip={perf_window['camera_stale_policy_skips']} "
                    f"camera_stale_brake={perf_window['camera_stale_brake_steps']}"
                )
                perf_window = new_perf_window()
                perf_window_started_at = time.perf_counter()

            step += 1

    except KeyboardInterrupt:
        emit("[InferVisionRT] interrupted")
    finally:
        if async_policy_worker is not None:
            async_policy_worker.close()
        if patch_heatmap_viewer is not None:
            patch_heatmap_viewer.close()
        try:
            manual_tx.send(throttle=0.0, brake=1.0, steering=0.0)
        except Exception:
            pass
        manual_tx.close()
        transform_tx.close()
        camera_rx.close()
        vinfo_rx.close()


if __name__ == "__main__":
    run(parse_args())
