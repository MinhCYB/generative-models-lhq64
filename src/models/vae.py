"""Convolutional Beta-VAE supporting 64x64, 128x128, and 256x256 RGB images (from scratch)."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder for 64/128/256 RGB images in [-1, 1]."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 256,
        base_channels: int = 64,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 64, 128, or 256.")
        self.latent_dim = latent_dim
        self.image_size = image_size
        c = base_channels

        enc_layers = []
        if image_size == 256:
            # 256 -> 128 -> 64
            enc_layers.extend(
                [
                    nn.Conv2d(in_channels, c // 4, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(c // 4),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(c // 4, c // 2, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            first_c = c // 2
        elif image_size == 128:
            # 128 -> 64
            enc_layers.extend(
                [
                    nn.Conv2d(in_channels, c // 2, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            first_c = c // 2
        else:
            first_c = in_channels

        # 64 -> 32 -> 16 -> 8 -> 4
        enc_layers.extend(
            [
                nn.Conv2d(first_c, c, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c * 4, c * 8, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c * 8),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        )
        self.encoder = nn.Sequential(*enc_layers)

        self.flat_dim = c * 8 * 4 * 4
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

        # Decoder: 4 -> 8 -> 16 -> 32 (-> 64 -> 128 -> 256)
        self.fc_decode = nn.Linear(latent_dim, self.flat_dim)
        dec_layers = [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 8, c * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 2, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        if image_size == 256:
            dec_layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, c // 2, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c // 2, c // 4, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(c // 4),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c // 4, in_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )
        elif image_size == 128:
            dec_layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, c // 2, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c // 2, in_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )
        else:
            dec_layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, in_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(z.size(0), -1, 4, 4)
        return self.decoder(h)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(
        self, num_samples: int, device: torch.device, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        if z is None:
            z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sample ELBO loss: MSE reconstruction + beta * KL divergence."""
    batch_size = target.size(0)
    recon_loss = F.mse_loss(recon, target, reduction="sum") / batch_size
    kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss
