#!/usr/bin/env python3
"""Run variable-mode pure-pursuit NPC control for a local MORAI suite.

This script intentionally does not control MORAI scenario state. It only reads
Vehicle Info and sends UDP Manual Control to selected non-ego cars.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morai_rl.track_geometry import TrackGeometry
from morai_rl.transport import (
    ManualControlSender,
    TransformControlSender,
    VehicleInfoReceiver,
)


def _parse_int_list(text: str) -> list[int]:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise ValueError("empty integer list")
    return values


def _parse_float_list(text: str) -> list[float]:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise ValueError("empty float list")
    return values


def _wrap_deg(value: float) -> float:
    while value > 180.0:
        value -= 360.0
    while value < -180.0:
        value += 360.0
    return value


def _speed_mps(vinfo: dict) -> float:
    vx = float(vinfo.get("vx", 0.0) or 0.0)
    vy = float(vinfo.get("vy", 0.0) or 0.0)
    vz = float(vinfo.get("vz", 0.0) or 0.0)
    return math.sqrt(vx * vx + vy * vy + vz * vz)


def _xy_distance(a: dict | None, b: dict | None) -> float | None:
    if a is None or b is None:
        return None
    ax = float(a.get("x", 0.0) or 0.0)
    ay = float(a.get("y", 0.0) or 0.0)
    bx = float(b.get("x", 0.0) or 0.0)
    by = float(b.get("y", 0.0) or 0.0)
    return math.hypot(ax - bx, ay - by)


class CenterlinePurePursuit:
    def __init__(
        self,
        car_ids: list[int],
        *,
        lookahead_min_m: float,
        lookahead_max_m: float,
        lookahead_gain: float,
        steer_divisor_deg: float,
    ):
        self.geo = TrackGeometry()
        self.centerline = self.geo._centerline
        self.tree = self.geo._centerline_tree
        self.n = len(self.centerline)
        self.lookahead_min_m = float(lookahead_min_m)
        self.lookahead_max_m = float(lookahead_max_m)
        self.lookahead_gain = float(lookahead_gain)
        self.steer_divisor_deg = float(steer_divisor_deg)
        self.last_idx = {int(car_id): 0 for car_id in car_ids}
        self.initialized = {int(car_id): False for car_id in car_ids}

    def _nearest_idx(self, car_id: int, x: float, y: float) -> int:
        if not self.initialized.get(car_id, False) or self.tree is None:
            if self.tree is not None:
                _, idx = self.tree.query([x, y])
                idx = int(idx)
            else:
                diffs = self.centerline[:, :2] - np.array([x, y], dtype=np.float64)
                idx = int(np.argmin(np.sum(diffs * diffs, axis=1)))
            self.last_idx[car_id] = idx
            self.initialized[car_id] = True
            return idx

        last = int(self.last_idx.get(car_id, 0))
        best_i = last
        best_d = float("inf")
        for off in range(-20, 180):
            idx = (last + off) % self.n
            dx = float(self.centerline[idx][0]) - x
            dy = float(self.centerline[idx][1]) - y
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_i = idx
        self.last_idx[car_id] = best_i
        return best_i

    def steer(self, car_id: int, vinfo: dict) -> float:
        x = float(vinfo.get("x", 0.0) or 0.0)
        y = float(vinfo.get("y", 0.0) or 0.0)
        yaw_deg = float(vinfo.get("rot_z", 0.0) or 0.0)
        speed_ms = _speed_mps(vinfo)
        nearest = self._nearest_idx(car_id, x, y)
        lookahead_m = min(
            self.lookahead_max_m,
            max(self.lookahead_min_m, self.lookahead_gain * speed_ms),
        )
        # Sangam centerline has roughly 2 m point spacing in this repo.
        lookahead_pts = max(6, int(round(lookahead_m / 2.0)))
        target_idx = (nearest + lookahead_pts) % self.n
        tx = float(self.centerline[target_idx][0])
        ty = float(self.centerline[target_idx][1])
        target_heading = math.degrees(math.atan2(ty - y, tx - x))
        err = _wrap_deg(target_heading - yaw_deg)
        return max(-1.0, min(1.0, err / self.steer_divisor_deg))

    def reset(self, car_id: int):
        self.initialized[int(car_id)] = False

    def pose_ahead(
        self,
        car_id: int,
        vinfo: dict,
        distance_m: float,
        lateral_offset_m: float,
    ) -> dict[str, float]:
        x = float(vinfo.get("x", 0.0) or 0.0)
        y = float(vinfo.get("y", 0.0) or 0.0)
        nearest = self._nearest_idx(car_id, x, y)
        target_idx = self.geo.find_idx_at_distance(nearest, float(distance_m))
        pt = self.geo._centerline[target_idx]
        next_pt = self.geo._centerline[(target_idx + 1) % self.n]
        heading = math.atan2(float(next_pt[1] - pt[1]), float(next_pt[0] - pt[0]))
        nx = -math.sin(heading)
        ny = math.cos(heading)
        z = 3.0
        if self.geo._centerline_3d is not None:
            z = float(self.geo._centerline_3d[target_idx][2]) + 0.5
        return {
            "x": float(pt[0] + nx * float(lateral_offset_m)),
            "y": float(pt[1] + ny * float(lateral_offset_m)),
            "z": float(z),
            "yaw_deg": math.degrees(heading),
            "idx": float(target_idx),
        }

    def pose_at_progress(
        self,
        progress: float,
        lateral_offset_m: float,
    ) -> dict[str, float]:
        idx = int((float(progress) % 1.0) * self.n) % self.n
        pt = self.geo._centerline[idx]
        next_pt = self.geo._centerline[(idx + 1) % self.n]
        heading = math.atan2(float(next_pt[1] - pt[1]), float(next_pt[0] - pt[0]))
        nx = -math.sin(heading)
        ny = math.cos(heading)
        z = 3.0
        if self.geo._centerline_3d is not None:
            z = float(self.geo._centerline_3d[idx][2]) + 0.5
        return {
            "x": float(pt[0] + nx * float(lateral_offset_m)),
            "y": float(pt[1] + ny * float(lateral_offset_m)),
            "z": float(z),
            "yaw_deg": math.degrees(heading),
            "idx": float(idx),
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run pure-pursuit NPCs for a MORAI local perception test"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--npc-cars", default="2,3,4,5,6",
                        help="1-based MORAI car ids to control")
    parser.add_argument("--speeds-kmh", default="60,80,100,110,120",
                        help="Target speeds for --npc-cars")
    parser.add_argument("--veh-info-ports", default="9210,9220,9230,9240,9250",
                        help="Vehicle Info UDP ports matching --npc-cars")
    parser.add_argument("--manual-base", type=int, default=9095,
                        help="Car_1 manual port; Car_N uses base + 2*(N-1)")
    parser.add_argument("--manual-stride", type=int, default=2)
    parser.add_argument("--transform-base", type=int, default=9096,
                        help="Car_1 transform port; Car_N uses base + 2*(N-1)")
    parser.add_argument("--transform-stride", type=int, default=2)
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument("--steps", type=int, default=0,
                        help="0 means run forever")
    parser.add_argument("--log-every", type=int, default=15)
    parser.add_argument("--lookahead-min-m", type=float, default=18.0)
    parser.add_argument("--lookahead-max-m", type=float, default=55.0)
    parser.add_argument("--lookahead-gain", type=float, default=0.85)
    parser.add_argument("--steer-divisor-deg", type=float, default=25.0)
    parser.add_argument("--idle-throttle", type=float, default=0.15)
    parser.add_argument("--throttle-kp", type=float, default=0.018)
    parser.add_argument("--brake-kp", type=float, default=0.030)
    parser.add_argument("--speed-deadband-kmh", type=float, default=2.0)
    parser.add_argument("--respawn-stuck", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Move stuck NPCs ahead on the route")
    parser.add_argument("--stuck-startup-grace-s", type=float, default=8.0)
    parser.add_argument("--stuck-speed-kmh", type=float, default=2.0)
    parser.add_argument("--stuck-dist-m", type=float, default=1.0)
    parser.add_argument("--stuck-seconds", type=float, default=5.0)
    parser.add_argument("--stuck-command-min-throttle", type=float, default=0.25)
    parser.add_argument("--stuck-command-max-brake", type=float, default=0.05)
    parser.add_argument("--respawn-ahead-min-m", type=float, default=140.0)
    parser.add_argument("--respawn-ahead-max-m", type=float, default=260.0)
    parser.add_argument("--respawn-lateral-offsets-m", default="0,-2,2",
                        help="Comma-separated lateral offsets sampled on respawn")
    parser.add_argument("--respawn-sample-attempts", type=int, default=8)
    parser.add_argument("--ego-veh-info-port", type=int, default=0,
                        help="Optional ego Vehicle Info port. When set, NPCs avoid "
                             "respawning too close to ego and can brake for close ego.")
    parser.add_argument("--ego-entity-id", default="Car_1")
    parser.add_argument("--ego-slowdown-distance-m", type=float, default=0.0,
                        help="If >0, begin reducing NPC throttle when ego is closer "
                             "than this XY distance.")
    parser.add_argument("--ego-stop-distance-m", type=float, default=0.0,
                        help="If >0, brake NPCs when ego is closer than this XY distance.")
    parser.add_argument("--respawn-ego-clearance-m", type=float, default=0.0,
                        help="If >0, reject stuck-respawn poses closer than this to ego.")
    parser.add_argument("--respawn-cooldown-s", type=float, default=6.0)
    parser.add_argument("--respawn-transform-repeats", type=int, default=5)
    parser.add_argument("--spawn-progresses", default="",
                        help="Optional initial track progress per NPC car")
    parser.add_argument("--spawn-lateral-offsets-m", default="0",
                        help="Initial spawn lateral offsets; one value or one per NPC")
    parser.add_argument("--spawn-transform-repeats", type=int, default=5)
    parser.add_argument("--spawn-settle-sec", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    car_ids = _parse_int_list(args.npc_cars)
    speeds = _parse_float_list(args.speeds_kmh)
    ports = _parse_int_list(args.veh_info_ports)
    if len(speeds) != len(car_ids):
        raise SystemExit("--speeds-kmh count must match --npc-cars")
    if len(ports) != len(car_ids):
        raise SystemExit("--veh-info-ports count must match --npc-cars")

    manual_ports = {
        car_id: int(args.manual_base) + (int(car_id) - 1) * int(args.manual_stride)
        for car_id in car_ids
    }
    transform_ports = {
        car_id: int(args.transform_base) + (int(car_id) - 1) * int(args.transform_stride)
        for car_id in car_ids
    }
    target_by_car = {car_id: float(speed) for car_id, speed in zip(car_ids, speeds)}
    vinfo_ports = {car_id: int(port) for car_id, port in zip(car_ids, ports)}
    lateral_offsets = _parse_float_list(args.respawn_lateral_offsets_m)
    spawn_progresses = _parse_float_list(args.spawn_progresses) if str(args.spawn_progresses).strip() else []
    spawn_offsets = _parse_float_list(args.spawn_lateral_offsets_m)
    if spawn_progresses and len(spawn_progresses) != len(car_ids):
        raise SystemExit("--spawn-progresses count must match --npc-cars")
    if len(spawn_offsets) not in (1, len(car_ids)):
        raise SystemExit("--spawn-lateral-offsets-m must have one value or match --npc-cars")

    print("[pp-npc] host=", args.host, sep="", flush=True)
    print("[pp-npc] hz=", args.hz, sep="", flush=True)
    for car_id in car_ids:
        print(
            f"[pp-npc] Car_{car_id}: vinfo={vinfo_ports[car_id]} "
            f"manual={manual_ports[car_id]} transform={transform_ports[car_id]} "
            f"target={target_by_car[car_id]:.0f}km/h",
            flush=True,
        )
    if args.respawn_stuck:
        print(
            "[pp-npc] stuck_respawn=on "
            f"speed<{args.stuck_speed_kmh:.1f}km/h "
            f"move<{args.stuck_dist_m:.1f}m "
            f"for>{args.stuck_seconds:.1f}s "
            f"ahead={args.respawn_ahead_min_m:.0f}-{args.respawn_ahead_max_m:.0f}m",
            flush=True,
        )
    ego_rx = None
    if int(args.ego_veh_info_port) > 0:
        print(
            "[pp-npc] ego_awareness=on "
            f"vinfo={int(args.ego_veh_info_port)} "
            f"entity={args.ego_entity_id} "
            f"slow<{float(args.ego_slowdown_distance_m):.1f}m "
            f"stop<{float(args.ego_stop_distance_m):.1f}m "
            f"respawn_clearance>{float(args.respawn_ego_clearance_m):.1f}m",
            flush=True,
        )
    if args.dry_run:
        return

    receivers = {car_id: VehicleInfoReceiver(port=vinfo_ports[car_id]) for car_id in car_ids}
    if int(args.ego_veh_info_port) > 0:
        ego_rx = VehicleInfoReceiver(port=int(args.ego_veh_info_port))
    senders = {
        car_id: ManualControlSender(host=args.host, port=manual_ports[car_id])
        for car_id in car_ids
    }
    transforms = {
        car_id: TransformControlSender(host=args.host, port=transform_ports[car_id])
        for car_id in car_ids
    }
    for rx in receivers.values():
        rx.open()
    if ego_rx is not None:
        ego_rx.open()

    controller = CenterlinePurePursuit(
        car_ids,
        lookahead_min_m=args.lookahead_min_m,
        lookahead_max_m=args.lookahead_max_m,
        lookahead_gain=args.lookahead_gain,
        steer_divisor_deg=args.steer_divisor_deg,
    )
    if spawn_progresses:
        for idx, car_id in enumerate(car_ids):
            lat = float(spawn_offsets[0 if len(spawn_offsets) == 1 else idx])
            pose = controller.pose_at_progress(spawn_progresses[idx], lat)
            for _ in range(max(1, int(args.spawn_transform_repeats))):
                senders[car_id].send(throttle=0.0, brake=1.0, steering=0.0)
                transforms[car_id].send(
                    x=pose["x"],
                    y=pose["y"],
                    z=pose["z"],
                    rot_x=0.0,
                    rot_y=0.0,
                    rot_z=pose["yaw_deg"],
                    steer=0.0,
                )
                time.sleep(0.03)
            controller.reset(car_id)
            print(
                f"[pp-npc] Car_{car_id} initial spawn "
                f"progress={float(spawn_progresses[idx]) % 1.0:.3f} "
                f"lat={lat:+.1f} to=({pose['x']:.1f},{pose['y']:.1f},{pose['z']:.1f}) "
                f"yaw={pose['yaw_deg']:.1f}",
                flush=True,
            )
        time.sleep(max(0.05, float(args.spawn_settle_sec)))

    dt = 1.0 / max(float(args.hz), 1.0)
    next_tick = time.monotonic()
    step = 0
    last_seen = {car_id: None for car_id in car_ids}
    last_ego = None
    start_time = time.monotonic()
    stuck_anchor_pos = {car_id: None for car_id in car_ids}
    stuck_anchor_time = {car_id: start_time for car_id in car_ids}
    last_respawn_time = {car_id: -1.0e9 for car_id in car_ids}
    try:
        while int(args.steps) <= 0 or step < int(args.steps):
            now = time.monotonic()
            now_wall = time.time()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick = max(next_tick + dt, time.monotonic())

            log_parts = []
            if ego_rx is not None:
                ego_vinfo = ego_rx.recv_latest_single(
                    timeout=0.0,
                    entity_id=str(args.ego_entity_id),
                )
                if ego_vinfo is not None:
                    last_ego = ego_vinfo
            for car_id in car_ids:
                entity_id = f"Car_{car_id}"
                vinfo = receivers[car_id].recv_latest_single(
                    timeout=0.002,
                    entity_id=entity_id,
                )
                if vinfo is None:
                    vinfo = last_seen.get(car_id)
                else:
                    last_seen[car_id] = vinfo
                if vinfo is None:
                    continue

                x = float(vinfo.get("x", 0.0) or 0.0)
                y = float(vinfo.get("y", 0.0) or 0.0)
                yaw_deg = float(vinfo.get("rot_z", 0.0) or 0.0)
                steer = controller.steer(car_id, vinfo)
                speed_kmh = _speed_mps(vinfo) * 3.6
                speed_err = target_by_car[car_id] - speed_kmh
                if speed_err > float(args.speed_deadband_kmh):
                    throttle = min(
                        1.0,
                        max(
                            0.0,
                            float(args.idle_throttle)
                            + float(args.throttle_kp) * speed_err,
                        ),
                    )
                    brake = 0.0
                elif speed_err < -float(args.speed_deadband_kmh):
                    throttle = 0.0
                    brake = min(
                        1.0,
                        max(0.0, float(args.brake_kp) * (-speed_err)),
                    )
                else:
                    throttle = max(0.0, min(1.0, float(args.idle_throttle)))
                    brake = 0.0

                ego_dist = _xy_distance(vinfo, last_ego)
                if ego_dist is not None:
                    stop_m = float(args.ego_stop_distance_m)
                    slow_m = float(args.ego_slowdown_distance_m)
                    if stop_m > 0.0 and ego_dist <= stop_m:
                        throttle = 0.0
                        brake = max(brake, 1.0)
                    elif slow_m > 0.0 and ego_dist <= slow_m:
                        denom = max(slow_m - max(stop_m, 0.0), 1.0)
                        ratio = max(
                            0.0,
                            min(1.0, (ego_dist - max(stop_m, 0.0)) / denom),
                        )
                        throttle = min(throttle, max(0.10, throttle * ratio))
                        brake = max(brake, min(0.45, (1.0 - ratio) * 0.45))

                if args.respawn_stuck:
                    anchor = stuck_anchor_pos.get(car_id)
                    if anchor is None:
                        stuck_anchor_pos[car_id] = (x, y)
                        stuck_anchor_time[car_id] = now
                    else:
                        moved = math.hypot(x - anchor[0], y - anchor[1])
                        commanded_move = (
                            throttle >= float(args.stuck_command_min_throttle)
                            and brake <= float(args.stuck_command_max_brake)
                        )
                        is_low_motion = (
                            speed_kmh <= float(args.stuck_speed_kmh)
                            and moved < float(args.stuck_dist_m)
                            and commanded_move
                            and now - start_time >= float(args.stuck_startup_grace_s)
                        )
                        cooldown_ok = (
                            now - last_respawn_time[car_id]
                            >= float(args.respawn_cooldown_s)
                        )
                        if not is_low_motion:
                            stuck_anchor_pos[car_id] = (x, y)
                            stuck_anchor_time[car_id] = now
                        elif (
                            now - stuck_anchor_time[car_id]
                            >= float(args.stuck_seconds)
                            and cooldown_ok
                        ):
                            ahead = float(args.respawn_ahead_min_m)
                            lateral = random.choice(lateral_offsets)
                            pose = None
                            attempts = max(1, int(args.respawn_sample_attempts))
                            min_ego_clearance = float(args.respawn_ego_clearance_m)
                            for _attempt in range(attempts):
                                ahead = random.uniform(
                                    float(args.respawn_ahead_min_m),
                                    float(args.respawn_ahead_max_m),
                                )
                                lateral = random.choice(lateral_offsets)
                                candidate = controller.pose_ahead(
                                    car_id,
                                    vinfo,
                                    distance_m=ahead,
                                    lateral_offset_m=lateral,
                                )
                                if last_ego is None or min_ego_clearance <= 0.0:
                                    pose = candidate
                                    break
                                dx = float(candidate["x"]) - float(
                                    last_ego.get("x", 0.0) or 0.0
                                )
                                dy = float(candidate["y"]) - float(
                                    last_ego.get("y", 0.0) or 0.0
                                )
                                if math.hypot(dx, dy) >= min_ego_clearance:
                                    pose = candidate
                                    break
                                pose = candidate
                            for _ in range(max(1, int(args.respawn_transform_repeats))):
                                senders[car_id].send(
                                    throttle=0.0,
                                    brake=1.0,
                                    steering=0.0,
                                )
                                transforms[car_id].send(
                                    x=pose["x"],
                                    y=pose["y"],
                                    z=pose["z"],
                                    rot_x=0.0,
                                    rot_y=0.0,
                                    rot_z=pose["yaw_deg"],
                                    steer=0.0,
                                )
                                time.sleep(0.03)
                            controller.reset(car_id)
                            stuck_anchor_pos[car_id] = (pose["x"], pose["y"])
                            stuck_anchor_time[car_id] = now
                            last_respawn_time[car_id] = now
                            print(
                                f"[pp-npc] Car_{car_id} STUCK respawn "
                                f"ahead={ahead:.1f}m lat={lateral:+.1f} "
                                f"to=({pose['x']:.1f},{pose['y']:.1f},{pose['z']:.1f}) "
                                f"yaw={pose['yaw_deg']:.1f}",
                                flush=True,
                            )

                senders[car_id].send(
                    throttle=throttle,
                    brake=brake,
                    steering=steer,
                )
                if int(args.log_every) > 0 and step % int(args.log_every) == 0:
                    try:
                        progress = controller.geo.get_track_progress(x, y)
                    except Exception:
                        progress = 0.0
                    try:
                        offset = controller.geo.get_signed_lateral_offset(x, y)
                    except Exception:
                        offset = 0.0
                    log_parts.append(
                        f"C{car_id}:{speed_kmh:5.1f}/{target_by_car[car_id]:.0f} "
                        f"p={progress:.3f} off={offset:+.1f} yaw={yaw_deg:+.1f} "
                        f"thr={throttle:.2f} brk={brake:.2f} str={steer:+.2f}"
                        + (f" ego={ego_dist:.1f}m" if ego_dist is not None else "")
                    )

            if log_parts:
                print(
                    f"[pp-npc step={step} t={now - start_time:.1f}s "
                    f"epoch={now_wall:.3f}] " + " | ".join(log_parts),
                    flush=True,
                )
            step += 1
    except KeyboardInterrupt:
        print("\n[pp-npc] interrupted", flush=True)
    finally:
        for sender in senders.values():
            try:
                sender.send(throttle=0.0, brake=1.0, steering=0.0)
                sender.close()
            except Exception:
                pass
        for transform in transforms.values():
            try:
                transform.close()
            except Exception:
                pass
        for rx in receivers.values():
            rx.close()
        if ego_rx is not None:
            ego_rx.close()


if __name__ == "__main__":
    main()
