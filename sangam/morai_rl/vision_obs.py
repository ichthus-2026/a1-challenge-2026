import numpy as np
try:
    import cv2
    _USE_CV2 = True
except ImportError:
    from PIL import Image
    _USE_CV2 = False


ACTOR_PROPRIO_DIM = 22
CRITIC_NUMERIC_DIM = 573
STATE_BASE_OBS_DIM = 573
DEPLOY_ACTOR_STATE_DIM = 574
DEFAULT_IMAGE_SIZE = (160, 120)


def _zero_camera_image(out_size=DEFAULT_IMAGE_SIZE) -> np.ndarray:
    w, h = (int(out_size[0]), int(out_size[1]))
    return np.zeros((h, w, 3), dtype=np.uint8)


def _safe_camera_image(image_rgb) -> np.ndarray:
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'expected HWC RGB image, got shape={arr.shape}')
    return arr.astype(np.uint8, copy=False)


def extract_actor_proprio(obs: np.ndarray) -> np.ndarray:
    """Return ego-only proprio slice for the vision actor."""
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 1:
        raise ValueError(f'expected 1D obs, got shape={obs.shape}')
    if obs.shape[0] < ACTOR_PROPRIO_DIM:
        raise ValueError(
            f'obs too small for actor proprio: {obs.shape[0]} < {ACTOR_PROPRIO_DIM}')
    return np.ascontiguousarray(obs[:ACTOR_PROPRIO_DIM], dtype=np.float32)


def extract_critic_numeric(obs: np.ndarray) -> np.ndarray:
    """Return privileged numeric slice for the asymmetric critic."""
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 1:
        raise ValueError(f'expected 1D obs, got shape={obs.shape}')
    if obs.shape[0] < CRITIC_NUMERIC_DIM:
        raise ValueError(
            f'obs too small for critic numeric: {obs.shape[0]} < {CRITIC_NUMERIC_DIM}')
    return np.ascontiguousarray(obs[:CRITIC_NUMERIC_DIM], dtype=np.float32)


def _center_square_crop(image_rgb: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    side = min(h, w)
    top = max((h - side) // 2, 0)
    left = max((w - side) // 2, 0)
    return image_rgb[top:top + side, left:left + side]


def preprocess_actor_image(
    image_rgb: np.ndarray,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop=False,
    as_uint8=True,
) -> np.ndarray:
    """Convert MORAI RGB image to actor tensor (C,H,W)."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f'expected HWC RGB image, got shape={image_rgb.shape}')

    work = image_rgb
    if center_crop:
        work = _center_square_crop(work)

    if _USE_CV2:
        arr = cv2.resize(work, tuple(out_size), interpolation=cv2.INTER_LINEAR)
    else:
        pil_img = Image.fromarray(work.astype(np.uint8), mode='RGB')
        pil_img = pil_img.resize(tuple(out_size), Image.BILINEAR)
        arr = np.asarray(pil_img, dtype=np.uint8)
    chw = np.transpose(arr, (2, 0, 1))
    dtype = np.uint8 if as_uint8 else np.float32
    out = np.ascontiguousarray(chw, dtype=dtype)
    if as_uint8:
        return out
    return out.astype(np.float32) / 255.0


def normalize_camera_views(
    image_rgb,
    *,
    n_cameras: int = 1,
    out_size=DEFAULT_IMAGE_SIZE,
    allow_single_camera_fallback: bool = False,
    fill_missing: bool = True,
):
    """Normalize one or many camera views into a fixed-length HWC RGB list."""
    n_cameras = max(1, int(n_cameras))
    zero = _zero_camera_image(out_size)

    if image_rgb is None:
        views = []
    elif isinstance(image_rgb, (list, tuple)):
        views = [
            None if view is None else _safe_camera_image(view)
            for view in image_rgb
        ]
    else:
        arr = np.asarray(image_rgb)
        if arr.ndim == 4 and arr.shape[-1] == 3:
            views = [_safe_camera_image(view) for view in arr]
        elif arr.ndim == 3 and arr.shape[2] == 3:
            views = [_safe_camera_image(arr)]
        else:
            raise ValueError(f'unsupported camera image shape={arr.shape}')

    if not views:
        return [zero.copy() for _ in range(n_cameras)]

    if n_cameras == 1:
        first = views[0]
        return [zero.copy() if first is None else first]

    if len(views) == 1 and allow_single_camera_fallback:
        first = zero.copy() if views[0] is None else views[0]
        return [np.array(first, copy=True) for _ in range(n_cameras)]

    if len(views) != n_cameras:
        raise ValueError(f'expected {n_cameras} camera views, got {len(views)}')

    normalized = []
    for view in views:
        if view is None:
            if not fill_missing:
                raise ValueError('camera view missing')
            normalized.append(zero.copy())
        else:
            normalized.append(view)
    return normalized


def build_actor_image(
    image_rgb,
    *,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop=False,
    image_uint8=True,
    n_cameras: int = 1,
    allow_single_camera_fallback: bool = False,
):
    """Convert one or many MORAI RGB views into actor-ready CHW/NCHW tensors."""
    views = normalize_camera_views(
        image_rgb,
        n_cameras=n_cameras,
        out_size=out_size,
        allow_single_camera_fallback=allow_single_camera_fallback,
        fill_missing=True,
    )
    encoded = [
        preprocess_actor_image(
            view,
            out_size=out_size,
            center_crop=center_crop,
            as_uint8=image_uint8,
        )
        for view in views
    ]
    if int(n_cameras) == 1:
        return encoded[0]
    return np.stack(encoded, axis=0)


def build_actor_critic_inputs(
    obs: np.ndarray,
    image_rgb: np.ndarray,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop=False,
    image_uint8=True,
    n_cameras: int = 1,
    allow_single_camera_fallback: bool = False,
    actor_proprio_dim: int | None = None,
    critic_numeric_dim: int | None = None,
):
    """Split current numeric obs and camera frame into actor/critic inputs."""
    if actor_proprio_dim is None:
        actor_proprio_dim = ACTOR_PROPRIO_DIM
    if critic_numeric_dim is None:
        critic_numeric_dim = CRITIC_NUMERIC_DIM
    actor_image = build_actor_image(
        image_rgb,
        out_size=out_size,
        center_crop=center_crop,
        image_uint8=image_uint8,
        n_cameras=n_cameras,
        allow_single_camera_fallback=allow_single_camera_fallback,
    )
    actor_proprio = extract_actor_state_numeric(obs, dim=actor_proprio_dim)
    critic_numeric = extract_state_numeric(obs, dim=critic_numeric_dim)
    return {
        'actor_image': actor_image,
        'actor_proprio': actor_proprio,
        'critic_numeric': critic_numeric,
    }


def extract_state_numeric(obs: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Return a contiguous numeric slice from the already-built state obs."""
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 1:
        raise ValueError(f'expected 1D obs, got shape={obs.shape}')
    if dim is None:
        dim = int(obs.shape[0])
    if obs.shape[0] < int(dim):
        raise ValueError(f'obs too small for dim={dim}: shape={obs.shape}')
    return np.ascontiguousarray(obs[:int(dim)], dtype=np.float32)


def extract_actor_state_numeric(obs: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Return actor-side numeric state with the same slicing as state SAC.

    The multighost state critic obs is 708 dims: 582 ego dims plus 126 ghost
    dims. Its actor sees 700 dims: ego without the 8 tire-only privileged dims
    plus the unchanged ghost tail. A plain ``obs[:700]`` silently shifts the
    ghost tail and corrupts the frozen state policy.
    """
    obs = np.asarray(obs, dtype=np.float32)
    if dim is None:
        return extract_state_numeric(obs, dim=None)
    dim = int(dim)
    try:
        from morai_rl.features import (
            MULTIGHOST_ACTOR_OBS_DIM,
            MULTIGHOST_FULL_OBS_DIM,
            NON_TIRE_OBS_INDICES,
            OBS_DIM,
        )
    except Exception:
        return extract_state_numeric(obs, dim=dim)

    if obs.shape[0] >= MULTIGHOST_FULL_OBS_DIM and dim == MULTIGHOST_ACTOR_OBS_DIM:
        keep_idx = list(NON_TIRE_OBS_INDICES) + list(range(OBS_DIM, MULTIGHOST_FULL_OBS_DIM))
        return np.ascontiguousarray(obs[keep_idx], dtype=np.float32)
    return extract_state_numeric(obs, dim=dim)


def extract_deploy_actor_state_numeric(obs: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Return deployable ego/map state for final vision actors.

    This path intentionally strips both privileged wheel-slip dims and the
    multi-ghost/opponent tail. For the current ghost feature layout:

    - full critic state: 708 = 582 ego + 126 opponent/ghost
    - deploy actor state: 574 = 582 ego - 8 per-wheel slip dims

    Opponent awareness must come from camera features in the final student.
    """
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 1:
        raise ValueError(f'expected 1D obs, got shape={obs.shape}')
    if dim is None:
        dim = DEPLOY_ACTOR_STATE_DIM
    dim = int(dim)
    try:
        from morai_rl.features import NON_TIRE_OBS_INDICES, OBS_DIM
    except Exception:
        return extract_state_numeric(obs, dim=dim)

    ego_keep = list(NON_TIRE_OBS_INDICES)
    if dim == len(ego_keep) and obs.shape[0] >= OBS_DIM:
        return np.ascontiguousarray(obs[ego_keep], dtype=np.float32)
    return extract_state_numeric(obs, dim=dim)


def build_deploy_vision_inputs(
    obs: np.ndarray,
    image_rgb: np.ndarray,
    actor_numeric_dim: int | None = None,
    critic_numeric_dim: int | None = None,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop=False,
    image_uint8=True,
    n_cameras: int = 1,
    allow_single_camera_fallback: bool = False,
):
    """Build inputs for final deployable camera+ego/map vision actors."""
    actor_image = build_actor_image(
        image_rgb,
        out_size=out_size,
        center_crop=center_crop,
        image_uint8=image_uint8,
        n_cameras=n_cameras,
        allow_single_camera_fallback=allow_single_camera_fallback,
    )
    actor_numeric = extract_deploy_actor_state_numeric(
        obs,
        dim=(DEPLOY_ACTOR_STATE_DIM if actor_numeric_dim is None else actor_numeric_dim),
    )
    critic_numeric = extract_state_numeric(
        obs,
        dim=(int(obs.shape[0]) if critic_numeric_dim is None else critic_numeric_dim),
    )
    return {
        'actor_image': actor_image,
        'actor_proprio': np.ascontiguousarray(actor_numeric, dtype=np.float32),
        'critic_numeric': critic_numeric,
    }


def _coerce_history_values(values, steps: int) -> np.ndarray:
    steps = max(int(steps), 0)
    if steps <= 0:
        return np.zeros((0,), dtype=np.float32)
    out = np.zeros((steps,), dtype=np.float32)
    if values is None:
        return out
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size <= 0:
        return out
    take = min(int(arr.size), steps)
    out[:take] = arr[:take]
    return out


def extract_state_numeric_history(
    *,
    steps: int,
    info: dict | None = None,
    ego_control_history=None,
) -> np.ndarray:
    """Return recent control history `[steer_delta_hist, accel_hist]`.

    The history order matches the existing 675-dim multicar temporal tail:
    `[prev_steer_delta_1..N, prev_accel_1..N]`.
    """
    steps = max(int(steps), 0)
    if steps <= 0:
        return np.zeros((0,), dtype=np.float32)

    if ego_control_history is not None:
        raw = np.asarray(ego_control_history, dtype=np.float32).reshape(-1)
        expected = 2 * steps
        out = np.zeros((expected,), dtype=np.float32)
        take = min(int(raw.size), expected)
        out[:take] = raw[:take]
        return np.ascontiguousarray(out, dtype=np.float32)

    payload = info or {}
    steer_hist = _coerce_history_values(payload.get('steer_delta_hist'), steps)
    accel_hist = _coerce_history_values(payload.get('accel_hist'), steps)
    return np.ascontiguousarray(
        np.concatenate([steer_hist, accel_hist], axis=0),
        dtype=np.float32,
    )


def build_map_vision_inputs(
    obs: np.ndarray,
    image_rgb: np.ndarray,
    bev_map: np.ndarray,
    ego_dim: int | None = None,
    critic_numeric_dim: int | None = None,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop: bool = False,
    image_uint8: bool = True,
    n_cameras: int = 1,
    allow_single_camera_fallback: bool = False,
) -> dict:
    """Build actor/critic inputs for the map-vision architecture.

    Args:
        obs:               Full state observation (1-D, length >= CRITIC_NUMERIC_DIM).
        image_rgb:         Camera frame (H, W, 3) uint8.
        bev_map:           Pre-rasterised BEV map (3, M, M) uint8 from BEVMapRasterizer.
        ego_dim:           Number of ego-state dims fed to actor (default: ACTOR_PROPRIO_DIM).
        critic_numeric_dim: Number of dims fed to critic (default: CRITIC_NUMERIC_DIM).

    Returns:
        dict with keys:
            actor_image   : (3, H, W) uint8 camera frame.
            actor_map     : (3, M, M) uint8 BEV map (passed through as-is).
            actor_proprio : (ego_dim,) float32 ego-state slice.
            critic_numeric: (critic_numeric_dim,) float32 full state slice.
    """
    if ego_dim is None:
        ego_dim = ACTOR_PROPRIO_DIM
    if critic_numeric_dim is None:
        critic_numeric_dim = CRITIC_NUMERIC_DIM

    actor_image   = build_actor_image(
        image_rgb,
        out_size=out_size,
        center_crop=center_crop,
        image_uint8=image_uint8,
        n_cameras=n_cameras,
        allow_single_camera_fallback=allow_single_camera_fallback,
    )
    actor_proprio = extract_actor_state_numeric(obs, dim=ego_dim)
    critic_numeric = extract_state_numeric(obs, dim=critic_numeric_dim)
    return {
        'actor_image':    actor_image,
        'actor_map':      np.ascontiguousarray(bev_map, dtype=np.uint8),
        'actor_proprio':  actor_proprio,
        'critic_numeric': critic_numeric,
    }


def build_state_vision_inputs(
    obs: np.ndarray,
    image_rgb: np.ndarray,
    actor_numeric_dim: int | None = None,
    actor_base_numeric_dim: int | None = None,
    critic_numeric_dim: int | None = None,
    state_numeric_history_steps: int = 0,
    info: dict | None = None,
    ego_control_history=None,
    out_size=DEFAULT_IMAGE_SIZE,
    center_crop=False,
    image_uint8=True,
    n_cameras: int = 1,
    allow_single_camera_fallback: bool = False,
):
    """Build hybrid state+vision inputs from raw state obs and camera image."""
    actor_image = build_actor_image(
        image_rgb,
        out_size=out_size,
        center_crop=center_crop,
        image_uint8=image_uint8,
        n_cameras=n_cameras,
        allow_single_camera_fallback=allow_single_camera_fallback,
    )
    actor_base_dim = (
        actor_numeric_dim
        if actor_base_numeric_dim is None
        else int(actor_base_numeric_dim)
    )
    actor_numeric = extract_actor_state_numeric(obs, dim=actor_base_dim)
    history_steps = max(int(state_numeric_history_steps), 0)
    if history_steps > 0:
        actor_numeric = np.concatenate(
            [
                actor_numeric,
                extract_state_numeric_history(
                    steps=history_steps,
                    info=info,
                    ego_control_history=ego_control_history,
                ),
            ],
            axis=0,
        ).astype(np.float32, copy=False)
    if actor_numeric_dim is not None and actor_numeric.shape[0] != int(actor_numeric_dim):
        raise ValueError(
            'actor_numeric_dim mismatch after history append: '
            f'expected {int(actor_numeric_dim)}, got {actor_numeric.shape[0]} '
            f'(base={actor_base_dim}, history_steps={history_steps})'
        )
    critic_numeric = extract_state_numeric(
        obs,
        dim=(int(actor_base_dim) if critic_numeric_dim is None else critic_numeric_dim),
    )
    return {
        'actor_image': actor_image,
        'actor_proprio': np.ascontiguousarray(actor_numeric, dtype=np.float32),
        'critic_numeric': critic_numeric,
    }
