"""Conditional Convolutional VAE (cVAE) for Semantic-to-Landscape 256x256 (from scratch)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.semantic import NUM_CLASSES


class _CondUpBlock(nn.Module):
    """Upsample + Conv2d block conditioned on spatially resized one-hot semantic mask."""

    def __init__(self, in_ch: int, out_ch: int, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + num_classes, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        m = F.interpolate(mask, size=h.shape[-2:], mode="nearest")
        return self.conv(torch.cat([h, m], dim=1))


class ConditionalConvVAE(nn.Module):
    """Conditional VAE encoding (image, mask) -> z and decoding (z, multi-scale mask) -> image."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = NUM_CLASSES,
        latent_dim: int = 128,
        base_channels: int = 64,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 128 or 256.")
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.image_size = image_size
        c = base_channels

        enc_in = in_channels + num_classes
        enc_layers = []
        if image_size == 256:
            enc_layers.extend(
                [
                    nn.Conv2d(enc_in, c // 4, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(c // 4),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(c // 4, c // 2, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            next_c = c // 2
        else:
            enc_layers.extend(
                [
                    nn.Conv2d(enc_in, c // 2, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            next_c = c // 2

        # 64 -> 32 -> 16 -> 8 -> 4
        enc_layers.extend(
            [
                nn.Conv2d(next_c, c, 4, 2, 1, bias=False),
                nn.BatchNorm2d(c),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c, c * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(c * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c * 2, c * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(c * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c * 4, c * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(c * 8),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        )
        self.encoder = nn.Sequential(*enc_layers)

        self.flat_dim = c * 8 * 4 * 4
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flat_dim)

        # Multi-scale mask-conditioned decoder: 4 -> 8 -> 16 -> 32 -> 64 -> 128 (-> 256)
        self.up_blocks = nn.ModuleList(
            [
                _CondUpBlock(c * 8, c * 4, num_classes),  # 8
                _CondUpBlock(c * 4, c * 2, num_classes),  # 16
                _CondUpBlock(c * 2, c, num_classes),      # 32
                _CondUpBlock(c, c // 2, num_classes),     # 64
            ]
        )
        if image_size == 256:
            self.up_blocks.append(_CondUpBlock(c // 2, c // 4, num_classes))  # 128
            out_in_ch = c // 4 + num_classes
        else:
            out_in_ch = c // 2 + num_classes

        self.final_up = nn.Upsample(scale_factor=2, mode="nearest")
        self.final_conv = nn.Sequential(
            nn.Conv2d(out_in_ch, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, mask], dim=1)).flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(z.size(0), -1, 4, 4)
        for blk in self.up_blocks:
            h = blk(h, mask)
        h = self.final_up(h)
        m = F.interpolate(mask, size=h.shape[-2:], mode="nearest")
        return self.final_conv(torch.cat([h, m], dim=1))

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, mask)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, mask)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(
        self, mask: torch.Tensor, z: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if z is None:
            z = torch.randn(mask.size(0), self.latent_dim, device=mask.device)
        return self.decode(z, mask)
