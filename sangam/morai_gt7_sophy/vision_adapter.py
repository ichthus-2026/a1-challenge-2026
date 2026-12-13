import math
import os
from pathlib import Path

import numpy as np

from morai_rl.track_geometry import TrackGeometry
from morai_rl.vision_obs import build_actor_image


GT7_ACTOR_PROPRIO_DIM = 17
GT7_ACTOR_TRACK_REL_DIM = 7
GT7_ACTOR_HEADING_DIM_PER_POINT = 2
GT7_ACTOR_CURVATURE_DIM_PER_POINT = 2
GT7_TRACK_POINT_COUNT = 20
GT7_TRACK_POINT_DIM = GT7_TRACK_POINT_COUNT * 9
GT7_OPP_AHEAD = 5
GT7_OPP_BEHIND = 5
GT7_OPP_DIM = (GT7_OPP_AHEAD + GT7_OPP_BEHIND) * 6
GT7_CRITIC_NUMERIC_DIM = GT7_ACTOR_PROPRIO_DIM + GT7_TRACK_POINT_DIM + GT7_OPP_DIM


class RunningNormalizer:
    """Welford running normalizer aligned with the GT7 reference code."""

    def __init__(self, dim, epsilon=1e-8, clip=10.0):
        self.dim = int(dim)
        self.epsilon = float(epsilon)
        self.clip = float(clip)
        self.count = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self._m2 = np.zeros(self.dim, dtype=np.float64)

    def update(self, x):
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(f"expected shape {(self.dim,)}, got {arr.shape}")
        self.count += 1
        delta = arr - self.mean
        self.mean += delta / self.count
        self._m2 += delta * (arr - self.mean)

    @property
    def std(self):
        if self.count < 2:
            return np.ones(self.dim, dtype=np.float64)
        return np.sqrt(self._m2 / (self.count - 1) + self.epsilon)

    def normalize(self, x):
        arr = np.asarray(x, dtype=np.float64)
        normed = (arr - self.mean) / self.std
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def export(self, prefix=""):
        return {
            f"{prefix}count": np.array(self.count),
            f"{prefix}mean": self.mean,
            f"{prefix}m2": self._m2,
        }

    def load_arrays(self, *, count, mean, m2):
        self.count = int(count)
        self.mean = np.asarray(mean, dtype=np.float64)
        self._m2 = np.asarray(m2, dtype=np.float64)


def normalizer_sidecar_path(ckpt_path):
    ckpt = Path(ckpt_path)
    return str(ckpt.with_name(f"{ckpt.stem}_gt7_norm.npz"))


class GT7SophyVisionInputAdapter:
    """Build GT7-Sophy actor/critic inputs while keeping train_morai runtime."""

    def __init__(
        self,
        geometry=None,
        out_size=(160, 120),
        center_crop=False,
        image_uint8=True,
        max_speed_mps=30.0,
        future_seconds=6.0,
        min_spacing_m=0.5,
        max_spacing_m=4.0,
        min_horizon_m=50.0,
        use_running_normalizer=True,
        n_cameras=1,
        allow_single_camera_fallback=False,
        actor_track_rel=False,
        actor_centerline_points=0,
        actor_heading_points=0,
        actor_curvature_points=0,
    ):
        self.geometry = geometry if geometry is not None else TrackGeometry()
        self.out_size = tuple(int(v) for v in out_size)
        self.center_crop = bool(center_crop)
        self.image_uint8 = bool(image_uint8)
        self.max_speed_mps = float(max_speed_mps)
        self.future_seconds = float(future_seconds)
        self.min_spacing_m = float(min_spacing_m)
        self.max_spacing_m = float(max_spacing_m)
        self.min_horizon_m = float(min_horizon_m)
        self.use_running_normalizer = bool(use_running_normalizer)
        self.n_cameras = max(1, int(n_cameras))
        self.allow_single_camera_fallback = bool(allow_single_camera_fallback)
        self.actor_track_rel = bool(actor_track_rel)
        self.actor_centerline_points = max(0, int(actor_centerline_points))
        self.actor_heading_points = max(0, int(actor_heading_points))
        self.actor_curvature_points = max(0, int(actor_curvature_points))
        self.actor_centerline_feat_dim = 2 * self.actor_centerline_points
        self.actor_heading_feat_dim = (
            GT7_ACTOR_HEADING_DIM_PER_POINT * self.actor_heading_points
        )
        self.actor_curvature_feat_dim = (
            GT7_ACTOR_CURVATURE_DIM_PER_POINT * self.actor_curvature_points
        )
        self.actor_proprio_dim = (
            GT7_ACTOR_PROPRIO_DIM
            + (GT7_ACTOR_TRACK_REL_DIM if self.actor_track_rel else 0)
            + self.actor_centerline_feat_dim
            + self.actor_heading_feat_dim
            + self.actor_curvature_feat_dim
        )
        self.critic_normalizer = RunningNormalizer(GT7_CRITIC_NUMERIC_DIM)
        self.actor_normalizer = RunningNormalizer(self.actor_proprio_dim)

    def save_normalizers(self, ckpt_path):
        path = normalizer_sidecar_path(ckpt_path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {}
        payload.update(self.critic_normalizer.export(prefix="critic_"))
        payload.update(self.actor_normalizer.export(prefix="actor_"))
        np.savez(path, **payload)
        return path

    def load_normalizers(self, ckpt_path):
        path = normalizer_sidecar_path(ckpt_path)
        if not os.path.exists(path):
            return False
        data = np.load(path)
        self.critic_normalizer.load_arrays(
            count=data["critic_count"],
            mean=data["critic_mean"],
            m2=data["critic_m2"],
        )
        self.actor_normalizer.load_arrays(
            count=data["actor_count"],
            mean=data["actor_mean"],
            m2=data["actor_m2"],
        )
        return True

    def build_batch(self, infos, images):
        if len(infos) != len(images):
            raise ValueError(f"mismatched batch sizes: {len(infos)} vs {len(images)}")

        actor_images = []
        actor_raws = []
        critic_raws = []
        for info, image in zip(infos, images):
            info = info or {}
            actor_images.append(
                build_actor_image(
                    image,
                    out_size=self.out_size,
                    center_crop=self.center_crop,
                    image_uint8=self.image_uint8,
                    n_cameras=self.n_cameras,
                    allow_single_camera_fallback=self.allow_single_camera_fallback,
                )
            )
            actor_raw = self._build_actor_proprio(info)
            critic_raw = np.concatenate(
                [
                    self._build_critic_proprio(info),
                    self._sample_track_points(info).reshape(-1),
                    self._build_opponent_grid(info).reshape(-1),
                ],
                axis=0,
            ).astype(np.float32)
            actor_raws.append(actor_raw)
            critic_raws.append(critic_raw)

        if self.use_running_normalizer:
            for critic_raw in critic_raws:
                self.critic_normalizer.update(critic_raw)
                self.critic_normalizer.update(critic_raw)
            for actor_raw in actor_raws:
                self.actor_normalizer.update(actor_raw)
            actor_props = [
                self.actor_normalizer.normalize(actor_raw)
                for actor_raw in actor_raws
            ]
            critic_numeric = [
                self.critic_normalizer.normalize(critic_raw)
                for critic_raw in critic_raws
            ]
        else:
            actor_props = actor_raws
            critic_numeric = critic_raws

        batch = []
        for actor_image, actor_proprio, critic_obs in zip(
            actor_images, actor_props, critic_numeric
        ):
            batch.append(
                {
                    "actor_image": actor_image,
                    "actor_proprio": np.asarray(actor_proprio, dtype=np.float32),
                    "critic_numeric": np.asarray(critic_obs, dtype=np.float32),
                }
            )
        return batch

    def _build_actor_proprio(self, info):
        speed_mps = float(info.get("speed_kmh", 0.0)) / 3.6
        yaw_rad = math.radians(float(info.get("yaw_deg", 0.0)))
        steer_norm = float(np.clip(info.get("sim_steer", 0.0), -1.0, 1.0))
        base = np.array(
            [
                float(info.get("vx", 0.0)),
                float(info.get("vy", 0.0)),
                float(info.get("vz", 0.0)),
                float(info.get("ang_vx", 0.0)),
                float(info.get("ang_vy", 0.0)),
                float(info.get("yaw_rate", 0.0)),
                float(info.get("accel_x", 0.0)),
                float(info.get("accel_y", 0.0)),
                float(info.get("accel_z", 0.0)),
                float(info.get("throttle", 0.0)),
                float(info.get("brake", 0.0)),
                steer_norm,
                float(info.get("roll_deg", 0.0)),
                float(info.get("pitch_deg", 0.0)),
                math.sin(yaw_rad),
                math.cos(yaw_rad),
                speed_mps / max(self.max_speed_mps, 1.0),
            ],
            dtype=np.float32,
        )
        extras = []
        if self.actor_track_rel:
            extras.append(self._build_actor_track_rel(info))
        if self.actor_centerline_points > 0:
            extras.append(self._build_actor_centerline_preview(info))
        if self.actor_heading_points > 0:
            extras.append(self._build_actor_heading_preview(info))
        if self.actor_curvature_points > 0:
            extras.append(self._build_actor_curvature_preview(info))
        if extras:
            return np.concatenate([base] + extras, axis=0).astype(np.float32)
        return base

    def _build_critic_proprio(self, info):
        speed_mps = float(info.get("speed_kmh", 0.0)) / 3.6
        progress = float(info.get("progress", 0.0)) % 1.0
        phase = 2.0 * math.pi * progress
        return np.array(
            [
                float(info.get("vx", 0.0)),
                float(info.get("vy", 0.0)),
                float(info.get("vz", 0.0)),
                float(info.get("ang_vx", 0.0)),
                float(info.get("ang_vy", 0.0)),
                float(info.get("yaw_rate", 0.0)),
                float(info.get("accel_x", 0.0)),
                float(info.get("accel_y", 0.0)),
                float(info.get("accel_z", 0.0)),
                float(info.get("throttle", 0.0)),
                float(info.get("brake", 0.0)),
                float(np.clip(info.get("sim_steer", 0.0), -1.0, 1.0)),
                math.sin(phase),
                math.cos(phase),
                math.sin(float(info.get("heading_err", 0.0))),
                1.0 if bool(info.get("wall_contact", False)) else 0.0,
                speed_mps / max(self.max_speed_mps, 1.0),
            ],
            dtype=np.float32,
        )

    def _sample_track_points(self, info):
        geo = self.geometry
        if (
            geo is None
            or geo._centerline_cumlen is None
            or geo._centerline_3d is None
            or geo._left_wall_aligned_3d is None
            or geo._right_wall_aligned_3d is None
        ):
            return np.zeros((GT7_TRACK_POINT_COUNT, 9), dtype=np.float32)

        x = float(info.get("ego_x", 0.0))
        y = float(info.get("ego_y", 0.0))
        z = float(info.get("ego_z", 0.0))
        yaw_deg = float(info.get("yaw_deg", 0.0))
        speed_mps = float(info.get("speed_kmh", 0.0)) / 3.6
        progress_m = float(info.get("progress", 0.0)) * float(geo.total_length)

        horizon = max(
            speed_mps * self.future_seconds,
            self.min_horizon_m,
            self.min_spacing_m * (GT7_TRACK_POINT_COUNT - 1),
        )
        spacing = float(
            np.clip(
                horizon / max(GT7_TRACK_POINT_COUNT - 1, 1),
                self.min_spacing_m,
                self.max_spacing_m,
            )
        )

        result = np.zeros((GT7_TRACK_POINT_COUNT, 9), dtype=np.float32)
        for i in range(GT7_TRACK_POINT_COUNT):
            arc_m = progress_m + i * spacing
            ext_pt = self._interpolate_arc(geo._left_wall_aligned_3d, arc_m)
            ctr_pt = self._interpolate_arc(geo._centerline_3d, arc_m)
            int_pt = self._interpolate_arc(geo._right_wall_aligned_3d, arc_m)
            for channel, world_pt in enumerate((ext_pt, ctr_pt, int_pt)):
                dx = float(world_pt[0] - x)
                dy = float(world_pt[1] - y)
                dz = float(world_pt[2] - z)
                rel_x, rel_y = self._rotate_world_to_ego(dx, dy, yaw_deg)
                base = channel * 3
                result[i, base:base + 3] = [rel_x, rel_y, dz]
        return result

    def _build_opponent_grid(self, info):
        return np.zeros((GT7_OPP_AHEAD + GT7_OPP_BEHIND, 6), dtype=np.float32)

    def _build_actor_track_rel(self, info):
        geo = self.geometry
        if geo is None:
            return np.zeros(GT7_ACTOR_TRACK_REL_DIM, dtype=np.float32)

        x = float(info.get("ego_x", 0.0))
        y = float(info.get("ego_y", 0.0))
        yaw_deg = float(info.get("yaw_deg", 0.0))
        progress = float(info.get("progress", 0.0)) % 1.0
        signed_offset = float(info.get("signed_offset", geo.get_signed_lateral_offset(x, y)))
        heading_err = float(info.get("heading_err", geo.get_heading_error(x, y, yaw_deg)))
        dist_left, dist_right = geo.get_wall_distances(x, y)
        half_width = float(max(geo.get_local_half_width(x, y), 1.0))
        phase = 2.0 * math.pi * progress
        return np.array(
            [
                float(np.clip(signed_offset / half_width, -2.0, 2.0)),
                math.sin(heading_err),
                math.cos(heading_err),
                float(np.clip(dist_left / half_width, 0.0, 3.0)),
                float(np.clip(dist_right / half_width, 0.0, 3.0)),
                math.sin(phase),
                math.cos(phase),
            ],
            dtype=np.float32,
        )

    def _build_actor_centerline_preview(self, info):
        geo = self.geometry
        if geo is None or geo._centerline_tree is None or geo._centerline is None:
            return np.zeros(self.actor_centerline_feat_dim, dtype=np.float32)

        x = float(info.get("ego_x", 0.0))
        y = float(info.get("ego_y", 0.0))
        yaw_deg = float(info.get("yaw_deg", 0.0))
        _, start_idx = geo._centerline_tree.query([x, y])
        start_idx = int(start_idx)

        preview = np.zeros(self.actor_centerline_feat_dim, dtype=np.float32)
        for i, dist_m in enumerate(self._actor_centerline_distances()):
            idx = geo._find_idx_at_distance(start_idx, float(dist_m))
            wx, wy = geo._centerline[idx]
            dx = float(wx - x)
            dy = float(wy - y)
            rel_x, rel_y = self._rotate_world_to_ego(dx, dy, yaw_deg)
            base = 2 * i
            preview[base:base + 2] = [rel_x, rel_y]
        return preview

    def _actor_centerline_distances(self):
        return self._actor_preview_distances(self.actor_centerline_points)

    def _actor_heading_distances(self):
        return self._actor_preview_distances(self.actor_heading_points)

    def _actor_curvature_distances(self):
        return self._actor_preview_distances(self.actor_curvature_points)

    def _actor_preview_distances(self, n_points):
        base = [5.0, 10.0, 20.0, 35.0, 50.0, 70.0, 90.0, 120.0]
        if n_points <= len(base):
            return base[:n_points]
        extra = [base[-1] + 30.0 * (i + 1) for i in range(n_points - len(base))]
        return base + extra

    def _build_actor_heading_preview(self, info):
        geo = self.geometry
        if geo is None:
            return np.zeros(self.actor_heading_feat_dim, dtype=np.float32)

        x = float(info.get("ego_x", 0.0))
        y = float(info.get("ego_y", 0.0))
        yaw_deg = float(info.get("yaw_deg", 0.0))
        preview = np.zeros(self.actor_heading_feat_dim, dtype=np.float32)
        for i, dist_m in enumerate(self._actor_heading_distances()):
            err = float(
                geo.get_heading_error_lookahead(
                    x, y, yaw_deg, lookahead_m=float(dist_m)
                )
            )
            base = 2 * i
            preview[base:base + 2] = [math.sin(err), math.cos(err)]
        return preview

    def _build_actor_curvature_preview(self, info):
        geo = self.geometry
        if geo is None:
            return np.zeros(self.actor_curvature_feat_dim, dtype=np.float32)

        x = float(info.get("ego_x", 0.0))
        y = float(info.get("ego_y", 0.0))
        preview = np.zeros(self.actor_curvature_feat_dim, dtype=np.float32)
        values = geo.get_curvature_lookahead(
            x, y, distances_m=tuple(self._actor_curvature_distances())
        )
        for i, (kappa, width_m) in enumerate(values):
            base = 2 * i
            preview[base] = float(np.clip(float(kappa) * 20.0, -3.0, 3.0))
            preview[base + 1] = float(np.clip(float(width_m) / 12.0, 0.0, 3.0))
        return preview

    def _interpolate_arc(self, points, arc_m):
        cumlen = self.geometry._centerline_cumlen
        total_length = float(self.geometry.total_length)
        if total_length <= 1e-6 or len(points) < 2:
            return np.asarray(points[0], dtype=np.float32)
        wrapped = float(arc_m % total_length)
        idx = int(np.searchsorted(cumlen, wrapped, side="right"))
        if idx <= 0:
            return np.asarray(points[0], dtype=np.float32)
        if idx >= len(cumlen):
            return np.asarray(points[-1], dtype=np.float32)
        prev_idx = idx - 1
        seg_start = float(cumlen[prev_idx])
        seg_end = float(cumlen[idx])
        if seg_end - seg_start <= 1e-6:
            return np.asarray(points[idx], dtype=np.float32)
        t = (wrapped - seg_start) / (seg_end - seg_start)
        interp = (1.0 - t) * np.asarray(points[prev_idx]) + t * np.asarray(points[idx])
        return np.asarray(interp, dtype=np.float32)

    @staticmethod
    def _rotate_world_to_ego(dx, dy, yaw_deg):
        yaw_rad = math.radians(float(yaw_deg))
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        rel_x = dx * cos_yaw + dy * sin_yaw
        rel_y = -dx * sin_yaw + dy * cos_yaw
        return float(rel_x), float(rel_y)
