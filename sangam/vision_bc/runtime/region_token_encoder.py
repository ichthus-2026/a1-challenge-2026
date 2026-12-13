"""Online image encoder for the patch-region-token DINOv3 localizer.

The residual BC policy was trained on a cached feature layout:

    concat[CLS(384), region_weighted_opp_token(384)]

This module exposes the same transform for live camera frames so the closed-loop
runner can feed the actor with the same 768-d feature distribution.
"""

from __future__ import annotations

import os
import pathlib
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {name!r}")


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def _torch_load_cross_platform_path(path: Path) -> dict:
    old_posix_path = pathlib.PosixPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        return torch.load(path, map_location="cpu", weights_only=False)
    finally:
        pathlib.PosixPath = old_posix_path


def _load_dino(
    weights_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    model_name: str = "dinov3_vits16",
) -> nn.Module:
    repo_candidates: list[Path] = []
    repo_env = os.environ.get("MORAI_DINOV3_REPO", "").strip()
    if repo_env:
        repo_candidates.append(Path(repo_env).expanduser())
    repo_candidates.append(Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov3_main")
    local_repo = next((path for path in repo_candidates if (path / "hubconf.py").exists()), None)
    if local_repo is not None:
        model = torch.hub.load(
            str(local_repo),
            model_name,
            source="local",
            pretrained=False,
            trust_repo=True,
        )
    else:
        model = torch.hub.load(
            "facebookresearch/dinov3",
            model_name,
            source="github",
            pretrained=False,
            trust_repo=True,
        )
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=False)
    model.eval().to(device)
    if amp_dtype != torch.float32:
        model = model.to(amp_dtype)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class _PatchRegionTokenLocalizer(nn.Module):
    def __init__(
        self,
        dino: nn.Module,
        amp_dtype: torch.dtype,
        hidden_dim: int,
        token_hidden_dim: int,
        exists_topk_patches: int,
        attention_temperature: float,
        exists_gate_mode: str = "none",
        exists_gate_threshold: float = 0.5,
        exists_gate_sharpness: float = 20.0,
        freeze_dino: bool = True,
    ) -> None:
        super().__init__()
        self.dino = dino
        self.amp_dtype = amp_dtype
        self.freeze_dino = bool(freeze_dino)
        self.feature_dim = int(getattr(dino, "embed_dim", 384))
        self.exists_topk_patches = int(exists_topk_patches)
        self.attention_temperature = max(float(attention_temperature), 1e-3)
        mode = str(exists_gate_mode or "none").lower()
        if mode not in {"none", "blend_global", "zero"}:
            raise ValueError(f"unsupported exists_gate_mode: {exists_gate_mode!r}")
        self.exists_gate_mode = mode
        self.exists_gate_threshold = float(exists_gate_threshold)
        self.exists_gate_sharpness = max(float(exists_gate_sharpness), 1e-3)
        self.patch_norm = nn.LayerNorm(self.feature_dim)
        self.region_head = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.exists_bias = nn.Parameter(torch.zeros(()))
        context_dim = self.feature_dim * 3 + 3
        self.token_norm = nn.LayerNorm(context_dim)
        self.token_trunk = nn.Sequential(
            nn.Linear(context_dim, token_hidden_dim),
            nn.GELU(),
            nn.Linear(token_hidden_dim, token_hidden_dim),
            nn.GELU(),
        )
        self.token_exists_head = nn.Linear(token_hidden_dim, 1)
        self.loc_head = nn.Linear(token_hidden_dim, 3)
        for param in self.dino.parameters():
            param.requires_grad_(not self.freeze_dino)

    def forward(self, image_u8: torch.Tensor) -> dict[str, torch.Tensor]:
        x = image_u8.float().div_(255.0)
        mean = IMAGENET_MEAN.to(device=x.device, dtype=self.amp_dtype)
        std = IMAGENET_STD.to(device=x.device, dtype=self.amp_dtype)
        x = x.to(self.amp_dtype)
        x = (x - mean) / std
        if self.freeze_dino:
            self.dino.eval()
            with torch.no_grad():
                out = self.dino.forward_features(x)
        else:
            self.dino.train(self.training)
            out = self.dino.forward_features(x)
        cls = out["x_norm_clstoken"].to(torch.float32)
        patches_raw = out["x_norm_patchtokens"].to(torch.float32)
        patches = self.patch_norm(patches_raw)
        patch_logits = self.region_head(patches).squeeze(-1)
        k = max(1, min(int(self.exists_topk_patches), int(patch_logits.shape[1])))
        topk = patch_logits.topk(k, dim=1).values
        region_exists_logit = topk.mean(dim=1) + self.exists_bias
        attn = F.softmax(patch_logits / self.attention_temperature, dim=1)
        opp_token = torch.sum(attn.unsqueeze(-1) * patches_raw, dim=1)
        global_token = patches_raw.mean(dim=1)
        logit_stats = torch.stack(
            [topk.mean(dim=1), patch_logits.amax(dim=1), patch_logits.mean(dim=1)],
            dim=-1,
        )
        context = self.token_norm(torch.cat([cls, opp_token, global_token, logit_stats], dim=-1))
        token_h = self.token_trunk(context)
        token_exists_logit = self.token_exists_head(token_h).squeeze(-1)
        exists_logit = 0.5 * (region_exists_logit + token_exists_logit)
        loc_pred = self.loc_head(token_h)
        exists_gate = torch.ones_like(exists_logit)
        if self.exists_gate_mode != "none":
            exists_prob = torch.sigmoid(exists_logit)
            exists_gate = torch.sigmoid(
                self.exists_gate_sharpness
                * (exists_prob - self.exists_gate_threshold)
            )
            if self.exists_gate_mode == "blend_global":
                opp_token = (
                    exists_gate.unsqueeze(-1) * opp_token
                    + (1.0 - exists_gate).unsqueeze(-1) * global_token
                )
            elif self.exists_gate_mode == "zero":
                opp_token = exists_gate.unsqueeze(-1) * opp_token
        return {
            "patch_logits": patch_logits,
            "region_exists_logit": region_exists_logit,
            "token_exists_logit": token_exists_logit,
            "exists_logit": exists_logit,
            "loc_pred": loc_pred,
            "opp_token": opp_token,
            "exists_gate": exists_gate,
            "cls_token": cls,
            "global_token": global_token,
        }


def load_region_token_model(
    checkpoint: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    weights_override: Path | None,
    exists_gate_mode: str = "none",
    exists_gate_threshold: float = 0.5,
    exists_gate_sharpness: float = 20.0,
) -> tuple[_PatchRegionTokenLocalizer, dict]:
    ckpt = _torch_load_cross_platform_path(checkpoint)
    if ckpt.get("model_name") != "patch_region_token_localizer":
        raise SystemExit(
            f"{checkpoint} is {ckpt.get('model_name')!r}; expected patch_region_token_localizer"
        )
    ckpt_args = ckpt.get("args", {})
    weights = weights_override or Path(str(ckpt.get("dinov3_weights", ckpt_args.get("dinov3_weights"))))
    model_name = str(ckpt.get("dinov3_model", ckpt_args.get("dinov3_model", "dinov3_vits16")))
    dino = _load_dino(weights, device, amp_dtype, model_name=model_name)
    if "dino_state_dict" in ckpt:
        dino.load_state_dict(ckpt["dino_state_dict"])
    model = _PatchRegionTokenLocalizer(
        dino,
        amp_dtype,
        hidden_dim=int(ckpt_args.get("hidden_dim", 256)),
        token_hidden_dim=int(ckpt_args.get("token_hidden_dim", 256)),
        exists_topk_patches=int(ckpt_args.get("exists_topk_patches", 16)),
        attention_temperature=float(ckpt_args.get("attention_temperature", 1.0)),
        exists_gate_mode=exists_gate_mode,
        exists_gate_threshold=exists_gate_threshold,
        exists_gate_sharpness=exists_gate_sharpness,
        freeze_dino=True,
    ).to(device)
    model.patch_norm.load_state_dict(ckpt["patch_norm_state_dict"])
    model.region_head.load_state_dict(ckpt["region_head_state_dict"])
    model.token_norm.load_state_dict(ckpt["token_norm_state_dict"])
    model.token_trunk.load_state_dict(ckpt["token_trunk_state_dict"])
    model.token_exists_head.load_state_dict(ckpt["token_exists_head_state_dict"])
    model.loc_head.load_state_dict(ckpt["loc_head_state_dict"])
    with torch.no_grad():
        model.exists_bias.copy_(ckpt["exists_bias"].to(device))
    model.eval()
    return model, ckpt


class RegionTokenEncoder:
    """Encode RGB camera frames into the 768-d residual-BC feature vector."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        dinov3_weights: str | Path | None = None,
        image_width: int = 512,
        image_height: int = 384,
        device: str | torch.device = "cuda",
        dtype: str = "bfloat16",
        exists_gate_enabled: bool = False,
        exists_gate_mode: str = "none",
        exists_gate_threshold: float = 0.5,
        exists_gate_sharpness: float = 20.0,
    ) -> None:
        if int(image_width) % 16 or int(image_height) % 16:
            raise ValueError("DINOv3 image width/height must be multiples of 16")
        self.checkpoint = Path(checkpoint)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.device = torch.device(device)
        self.amp_dtype = _dtype_from_name(dtype)
        gate_mode = str(exists_gate_mode or "none").lower()
        if bool(exists_gate_enabled) and gate_mode == "none":
            gate_mode = "blend_global"
        if not bool(exists_gate_enabled):
            gate_mode = "none"
        self.exists_gate_enabled = gate_mode != "none"
        self.exists_gate_mode = gate_mode
        self.exists_gate_threshold = float(exists_gate_threshold)
        self.exists_gate_sharpness = float(exists_gate_sharpness)
        weights = Path(dinov3_weights) if dinov3_weights else None
        self.model, self.checkpoint_meta = load_region_token_model(
            self.checkpoint,
            self.device,
            self.amp_dtype,
            weights,
            exists_gate_mode=self.exists_gate_mode,
            exists_gate_threshold=self.exists_gate_threshold,
            exists_gate_sharpness=self.exists_gate_sharpness,
        )
        self.model.eval()
        self.feature_dim = int(getattr(self.model, "feature_dim", 384)) * 2

    def load_paths(self, paths: Iterable[str | Path]) -> torch.Tensor:
        frames = []
        for path in paths:
            img = Image.open(path).convert("RGB").resize(
                (self.image_width, self.image_height),
                Image.BILINEAR,
            )
            frames.append(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy())
        if not frames:
            raise ValueError("empty image path batch")
        return torch.from_numpy(np.stack(frames, axis=0))

    def prepare_rgb_frames(self, frames: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Normalize common RGB layouts into uint8 ``(B,C,H,W)``.

        The live MORAI camera path is expected to provide RGB frames. If a frame
        is already resized to the configured dimensions, this function avoids a
        PIL roundtrip. Otherwise use ``load_paths`` or resize before calling.
        """
        if isinstance(frames, np.ndarray):
            tensor = torch.from_numpy(frames)
        else:
            tensor = frames.detach().cpu()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4:
            raise ValueError(f"expected (B,H,W,C) or (B,C,H,W), got {tuple(tensor.shape)}")
        if tensor.shape[-1] == 3:
            tensor = tensor.permute(0, 3, 1, 2)
        if tensor.shape[1] != 3:
            raise ValueError(f"expected RGB channel count 3, got shape {tuple(tensor.shape)}")
        if tensor.shape[-2:] != (self.image_height, self.image_width):
            raise ValueError(
                f"expected resized frames {(self.image_height, self.image_width)}, "
                f"got {tuple(tensor.shape[-2:])}"
            )
        if tensor.dtype != torch.uint8:
            tensor = tensor.clamp(0, 255).to(torch.uint8)
        return tensor.contiguous()

    @torch.inference_mode()
    def encode_u8_chw(
        self,
        frames_u8_chw: torch.Tensor,
        *,
        return_cpu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(features, exists_prob)`` as float32 tensors.

        By default outputs stay CPU-compatible for the offline cache/training
        callers. Realtime inference can set ``return_cpu=False`` to avoid a
        CPU roundtrip before the policy actor consumes the features.
        """
        if frames_u8_chw.ndim != 4 or frames_u8_chw.shape[1] != 3:
            raise ValueError(f"expected uint8 (B,C,H,W), got {tuple(frames_u8_chw.shape)}")
        batch = frames_u8_chw.to(self.device, non_blocking=True)
        out = self.model(batch)
        features = torch.cat([out["cls_token"], out["opp_token"]], dim=-1).to(torch.float32)
        exists_prob = torch.sigmoid(out["exists_logit"]).to(torch.float32)
        if not return_cpu:
            return features, exists_prob
        return features.cpu(), exists_prob.cpu()

    @torch.inference_mode()
    def encode_u8_chw_debug(
        self,
        frames_u8_chw: torch.Tensor,
        *,
        return_cpu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return features, image-level exists prob, and per-patch probability."""
        if frames_u8_chw.ndim != 4 or frames_u8_chw.shape[1] != 3:
            raise ValueError(f"expected uint8 (B,C,H,W), got {tuple(frames_u8_chw.shape)}")
        batch = frames_u8_chw.to(self.device, non_blocking=True)
        out = self.model(batch)
        features = torch.cat([out["cls_token"], out["opp_token"]], dim=-1).to(torch.float32)
        exists_prob = torch.sigmoid(out["exists_logit"]).to(torch.float32)
        patch_prob = torch.sigmoid(out["patch_logits"]).to(torch.float32)
        if not return_cpu:
            return features, exists_prob, patch_prob.detach().cpu()
        return features.cpu(), exists_prob.cpu(), patch_prob.cpu()

    @torch.inference_mode()
    def encode_paths(
        self,
        paths: Iterable[str | Path],
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        paths = list(paths)
        features: list[np.ndarray] = []
        exists: list[np.ndarray] = []
        for start in range(0, len(paths), int(batch_size)):
            frames = self.load_paths(paths[start:start + int(batch_size)])
            feat, prob = self.encode_u8_chw(frames)
            features.append(feat.numpy())
            exists.append(prob.numpy())
        return np.concatenate(features, axis=0), np.concatenate(exists, axis=0)
