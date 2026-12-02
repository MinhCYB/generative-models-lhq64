"""Conditional GAN (Pix2Pix U-Net + Noise Injection & PatchGAN) for Semantic-to-Landscape."""

from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from src.models.dcgan import init_dcgan_weights
from src.semantic import NUM_CLASSES


class _DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_norm: bool = True) -> None:
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not use_norm)]
        if use_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpSkipBlock(nn.Module):
    """Anti-checkerboard Upsample + Conv2d block with U-Net skip connection."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        h = self.block(x)
        return torch.cat([h, skip], dim=1)


class ConditionalUNetGenerator(nn.Module):
    """Pix2Pix-style U-Net Generator taking (8-ch mask + 1-ch spatial noise + z_style)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        latent_dim: int = 64,
        base_channels: int = 64,
        out_channels: int = 3,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 128 or 256.")
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.image_size = image_size
        c = base_channels

        # Input: mask (8ch) + spatial noise map (1ch) = 9ch
        in_ch = num_classes + 1
        if image_size == 256:
            self.d1 = _DownBlock(in_ch, c // 2, use_norm=False)  # 128, 32
            self.d2 = _DownBlock(c // 2, c)                      # 64, 64
        else:
            self.d1 = _DownBlock(in_ch, c, use_norm=False)       # 64, 64
            self.d2 = None

        self.d3 = _DownBlock(c, c * 2)      # 32, 128
        self.d4 = _DownBlock(c * 2, c * 4)  # 16, 256
        self.d5 = _DownBlock(c * 4, c * 8)  # 8, 512
        self.d6 = _DownBlock(c * 8, c * 8)  # 4, 512

        # Inject latent vector z into bottleneck for multimodal style variation
        self.z_proj = nn.Linear(latent_dim, c * 8)

        self.u5 = _UpSkipBlock(c * 8, c * 8, dropout=0.3)   # -> 8, concat 512+512=1024
        self.u4 = _UpSkipBlock(c * 16, c * 4, dropout=0.2)  # -> 16, concat 256+256=512
        self.u3 = _UpSkipBlock(c * 8, c * 2)                # -> 32, concat 128+128=256
        self.u2 = _UpSkipBlock(c * 4, c)                    # -> 64, concat 64+64=128

        if image_size == 256:
            self.u1 = _UpSkipBlock(c * 2, c // 2)           # -> 128, concat 32+32=64
            final_in = c
        else:
            self.u1 = None
            final_in = c * 2

        self.final_out = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(final_in, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.apply(init_dcgan_weights)

    def forward(
        self,
        mask: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        noise_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = mask.shape
        if z is None:
            z = torch.randn(b, self.latent_dim, device=mask.device, dtype=mask.dtype)
        if noise_map is None:
            noise_map = torch.randn(b, 1, h, w, device=mask.device, dtype=mask.dtype)

        x = torch.cat([mask, noise_map], dim=1)
        e1 = self.d1(x)
        if self.image_size == 256:
            e2 = self.d2(e1)
            e3 = self.d3(e2)
        else:
            e2 = e1
            e3 = self.d3(e1)

        e4 = self.d4(e3)
        e5 = self.d5(e4)
        e6 = self.d6(e5)

        # Bottleneck style conditioning
        e6 = e6 + self.z_proj(z).view(b, -1, 1, 1)

        u = self.u5(e6, e5)
        u = self.u4(u, e4)
        u = self.u3(u, e3)
        u = self.u2(u, e2)
        if self.image_size == 256:
            u = self.u1(u, e1)
        return self.final_out(u)

    @torch.no_grad()
    def sample(
        self,
        mask: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        noise_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(mask, z=z, noise_map=noise_map)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN Discriminator with Spectral Normalization (raw patch logits)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 64,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels

        def sn_conv(ic: int, oc: int, k: int, s: int, p: int) -> nn.Module:
            layer = nn.Conv2d(ic, oc, kernel_size=k, stride=s, padding=p)
            return spectral_norm(layer) if use_spectral_norm else layer

        self.net = nn.Sequential(
            sn_conv(in_channels + num_classes, c, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            sn_conv(c, c * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            sn_conv(c * 2, c * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            sn_conv(c * 4, c * 8, 4, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            sn_conv(c * 8, 1, 4, 1, 1),
        )
        self.apply(init_dcgan_weights)

    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([img, mask], dim=1))
