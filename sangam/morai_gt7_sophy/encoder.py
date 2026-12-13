import torch
import torch.nn as nn
import torch.nn.functional as F


class CameraCNN(nn.Module):
    """Three-layer camera encoder used by the GT7-Sophy actor."""

    def __init__(self, in_channels=3, img_h=120, img_w=160, out_dim=512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((12, 12))
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_h, img_w)
            conv_out = int(self.pool(self.conv(dummy)).numel())
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )
        self.out_dim = int(out_dim)

    def forward(self, image):
        return self.proj(self.pool(self.conv(image)))


class MultiCameraEncoder(nn.Module):
    """Fuse multiple camera views into one feature vector."""

    def __init__(
        self,
        n_cameras=1,
        img_h=120,
        img_w=160,
        in_channels=3,
        cnn_out_dim=512,
        fused_dim=512,
        shared_weights=True,
    ):
        super().__init__()
        self.n_cameras = int(n_cameras)
        if shared_weights:
            shared = CameraCNN(
                in_channels=in_channels,
                img_h=img_h,
                img_w=img_w,
                out_dim=cnn_out_dim,
            )
            self.cnns = nn.ModuleList([shared for _ in range(self.n_cameras)])
            self._shared_cnn = shared
            self._use_shared = True
        else:
            self.cnns = nn.ModuleList(
                [
                    CameraCNN(
                        in_channels=in_channels,
                        img_h=img_h,
                        img_w=img_w,
                        out_dim=cnn_out_dim,
                    )
                    for _ in range(self.n_cameras)
                ]
            )
            self._shared_cnn = None
            self._use_shared = False

        self.fusion = nn.Sequential(
            nn.Linear(self.n_cameras * cnn_out_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ReLU(),
        )
        self.out_dim = int(fused_dim)

    def forward(self, images):
        if images.ndim != 5:
            raise ValueError(
                f"expected multi-camera image shape (B,N,C,H,W), got {tuple(images.shape)}"
            )
        feats = []
        for cam_idx in range(self.n_cameras):
            cam_image = images[:, cam_idx]
            if self._use_shared:
                feat = self._shared_cnn(cam_image)
            else:
                feat = self.cnns[cam_idx](cam_image)
            feats.append(feat)
        return self.fusion(torch.cat(feats, dim=-1))


def random_shift_aug(images, pad=4):
    """Random shift augmentation that works for 4D/5D/6D image batches."""

    if images.ndim < 4:
        raise ValueError(f"expected at least 4 dims, got {tuple(images.shape)}")
    lead_shape = images.shape[:-3]
    channels, height, width = images.shape[-3:]
    flat = images.reshape(-1, channels, height, width)
    padded = F.pad(flat, [pad] * 4, mode="reflect")

    max_off = 2 * pad + 1
    top = torch.randint(0, max_off, (flat.shape[0],), device=flat.device)
    left = torch.randint(0, max_off, (flat.shape[0],), device=flat.device)

    out = torch.empty_like(flat)
    for idx in range(flat.shape[0]):
        h0 = int(top[idx].item())
        w0 = int(left[idx].item())
        out[idx] = padded[idx, :, h0 : h0 + height, w0 : w0 + width]
    return out.reshape(*lead_shape, channels, height, width)
