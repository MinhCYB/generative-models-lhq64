"""DCGAN Generator and Discriminator for 64x64 RGB image generation (from scratch)."""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def init_dcgan_weights(module: nn.Module) -> None:
    """Initialize weights following Radford et al. (2015) DCGAN guidelines."""
    classname = module.__class__.__name__
    if "Conv" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class DCGANGenerator(nn.Module):
    """DCGAN Generator mapping z ~ N(0, I) to 64x64x3 images in [-1, 1]."""

    def __init__(
        self,
        latent_dim: int = 128,
        base_channels: int = 64,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        c = base_channels

        # 1 -> 4 -> 8 -> 16 -> 32 -> 64
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, c * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c * 8),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 8, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )
        self.apply(init_dcgan_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.view(z.size(0), self.latent_dim, 1, 1)
        return self.net(z)

    @torch.no_grad()
    def sample(
        self, num_samples: int, device: torch.device, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        if z is None:
            z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.forward(z)


class DCGANDiscriminator(nn.Module):
    """DCGAN Discriminator outputting raw logits (AMP-safe with BCEWithLogitsLoss)."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        c = base_channels

        def conv_layer(in_c: int, out_c: int, k: int, s: int, p: int, bias: bool = False) -> nn.Module:
            layer = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=bias)
            return spectral_norm(layer) if use_spectral_norm else layer

        # 64 -> 32 -> 16 -> 8 -> 4 -> 1
        layers = [
            conv_layer(in_channels, c, 4, 2, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            conv_layer(c, c * 2, 4, 2, 1, bias=use_spectral_norm),
            *([] if use_spectral_norm else [nn.BatchNorm2d(c * 2)]),
            nn.LeakyReLU(0.2, inplace=True),
            conv_layer(c * 2, c * 4, 4, 2, 1, bias=use_spectral_norm),
            *([] if use_spectral_norm else [nn.BatchNorm2d(c * 4)]),
            nn.LeakyReLU(0.2, inplace=True),
            conv_layer(c * 4, c * 8, 4, 2, 1, bias=use_spectral_norm),
            *([] if use_spectral_norm else [nn.BatchNorm2d(c * 8)]),
            nn.LeakyReLU(0.2, inplace=True),
            conv_layer(c * 8, 1, 4, 1, 0, bias=True),
        ]
        self.net = nn.Sequential(*layers)
        self.apply(init_dcgan_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)
