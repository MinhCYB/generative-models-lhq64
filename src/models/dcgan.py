"""DCGAN Generator & Discriminator supporting 64/128/256 RGB images (from scratch).

Uses Upsample + Conv2d in Generator to eliminate checkerboard artifacts, and
Spectral Normalization in Discriminator for stable training with Hinge Loss.
"""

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


def _up_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class DCGANGenerator(nn.Module):
    """Anti-checkerboard DCGAN Generator mapping z ~ N(0, I) to 64/128/256 RGB in [-1, 1]."""

    def __init__(
        self,
        latent_dim: int = 128,
        base_channels: int = 64,
        out_channels: int = 3,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 64, 128, or 256.")
        self.latent_dim = latent_dim
        self.image_size = image_size
        c = base_channels

        # 1 -> 4 -> 8 -> 16 -> 32
        layers = [
            nn.ConvTranspose2d(latent_dim, c * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c * 8),
            nn.ReLU(inplace=True),
            _up_block(c * 8, c * 4),
            _up_block(c * 4, c * 2),
            _up_block(c * 2, c),
        ]
        if image_size == 256:
            # 32 -> 64 -> 128 -> 256
            layers.extend(
                [
                    _up_block(c, c // 2),
                    _up_block(c // 2, c // 4),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c // 4, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )
        elif image_size == 128:
            # 32 -> 64 -> 128
            layers.extend(
                [
                    _up_block(c, c // 2),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c // 2, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )
        else:
            # 32 -> 64
            layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.Tanh(),
                ]
            )

        self.net = nn.Sequential(*layers)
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
    """DCGAN Discriminator outputting raw logits for 64/128/256 RGB images."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        use_spectral_norm: bool = True,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 64, 128, or 256.")
        self.image_size = image_size
        c = base_channels

        def conv_layer(in_c: int, out_c: int, k: int, s: int, p: int, bias: bool = False) -> nn.Module:
            layer = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=bias)
            return spectral_norm(layer) if use_spectral_norm else layer

        def down_block(in_c: int, out_c: int, first: bool = False):
            blk = [conv_layer(in_c, out_c, 4, 2, 1, bias=(first or use_spectral_norm))]
            if not first and not use_spectral_norm:
                blk.append(nn.BatchNorm2d(out_c))
            blk.append(nn.LeakyReLU(0.2, inplace=True))
            return blk

        layers = []
        if image_size == 256:
            # 256 -> 128 -> 64 -> 32
            layers.extend(down_block(in_channels, c // 4, first=True))
            layers.extend(down_block(c // 4, c // 2))
            layers.extend(down_block(c // 2, c))
        elif image_size == 128:
            # 128 -> 64 -> 32
            layers.extend(down_block(in_channels, c // 2, first=True))
            layers.extend(down_block(c // 2, c))
        else:
            # 64 -> 32
            layers.extend(down_block(in_channels, c, first=True))

        # 32 -> 16 -> 8 -> 4 -> 1
        layers.extend(down_block(c, c * 2))
        layers.extend(down_block(c * 2, c * 4))
        layers.extend(down_block(c * 4, c * 8))
        layers.append(conv_layer(c * 8, 1, 4, 1, 0, bias=True))

        self.net = nn.Sequential(*layers)
        self.apply(init_dcgan_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)
