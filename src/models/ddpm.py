"""Compact UNet and Gaussian Diffusion (DDPM + DDIM) supporting 64, 128, and 256."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Residual block with GroupNorm, SiLU, and FiLM-style time conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Multi-head spatial self-attention at 16x16 and 8x8 for global layout coherence."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = c // self.num_heads

        q = q.view(b, self.num_heads, head_dim, h * w).transpose(-2, -1)
        k = k.view(b, self.num_heads, head_dim, h * w).transpose(-2, -1)
        v = v.view(b, self.num_heads, head_dim, h * w).transpose(-2, -1)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class CompactUNet(nn.Module):
    """Compact UNet (~10-13M params with base_channels=64) supporting 64, 128, and 256."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        image_size: int = 256,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}. Expected 64, 128, or 256.")
        self.image_size = image_size
        c = base_channels
        time_dim = c * 4

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(c),
            nn.Linear(c, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Lightweight outer 256x256 stage (c // 2 channels keeps VRAM comfortable on A100/L4)
        if image_size == 256:
            self.init_conv = nn.Conv2d(in_channels, c // 2, kernel_size=3, padding=1)
            self.down_256 = ResBlock(c // 2, c // 2, time_dim)
            self.pool_256 = nn.Conv2d(c // 2, c, kernel_size=4, stride=2, padding=1)
        else:
            self.init_conv = nn.Conv2d(in_channels, c, kernel_size=3, padding=1)

        if image_size >= 128:
            self.down0_1 = ResBlock(c, c, time_dim)
            self.down0_2 = ResBlock(c, c, time_dim)
            self.pool0 = nn.Conv2d(c, c, kernel_size=4, stride=2, padding=1)

        # Core stages: 64 -> 32 -> 16 -> 8
        self.down1_1 = ResBlock(c, c, time_dim)
        self.down1_2 = ResBlock(c, c, time_dim)
        self.pool1 = nn.Conv2d(c, c, kernel_size=4, stride=2, padding=1)

        self.down2_1 = ResBlock(c, c * 2, time_dim)
        self.down2_2 = ResBlock(c * 2, c * 2, time_dim)
        self.pool2 = nn.Conv2d(c * 2, c * 2, kernel_size=4, stride=2, padding=1)

        self.down3_1 = ResBlock(c * 2, c * 4, time_dim)
        self.down3_attn = SelfAttention2d(c * 4, num_heads=4)
        self.down3_2 = ResBlock(c * 4, c * 4, time_dim)
        self.pool3 = nn.Conv2d(c * 4, c * 4, kernel_size=4, stride=2, padding=1)

        # Bottleneck at 8x8
        self.mid1 = ResBlock(c * 4, c * 4, time_dim)
        self.mid_attn = SelfAttention2d(c * 4, num_heads=4)
        self.mid2 = ResBlock(c * 4, c * 4, time_dim)

        # Upsampling path: 8 -> 16 -> 32 -> 64 (-> 128 -> 256)
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 4, kernel_size=3, padding=1),
        )
        self.up3_1 = ResBlock(c * 8, c * 4, time_dim)
        self.up3_attn = SelfAttention2d(c * 4, num_heads=4)
        self.up3_2 = ResBlock(c * 4, c * 2, time_dim)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=1),
        )
        self.up2_1 = ResBlock(c * 4, c * 2, time_dim)
        self.up2_2 = ResBlock(c * 2, c, time_dim)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, c, kernel_size=3, padding=1),
        )
        self.up1_1 = ResBlock(c * 2, c, time_dim)
        self.up1_2 = ResBlock(c, c, time_dim)

        if image_size >= 128:
            self.up0 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(c, c, kernel_size=3, padding=1),
            )
            self.up0_1 = ResBlock(c * 2, c, time_dim)
            self.up0_2 = ResBlock(c, c, time_dim)

        if image_size == 256:
            self.up_256 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(c, c // 2, kernel_size=3, padding=1),
            )
            self.up_256_1 = ResBlock(c, c // 2, time_dim)
            self.out_norm = nn.GroupNorm(8, c // 2)
            self.out_conv = nn.Conv2d(c // 2, out_channels, kernel_size=3, padding=1)
        else:
            self.out_norm = nn.GroupNorm(8, c)
            self.out_conv = nn.Conv2d(c, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h = self.init_conv(x)

        if self.image_size == 256:
            d_256 = self.down_256(h, t_emb)  # 256x256, c//2
            h = self.pool_256(d_256)  # 128x128, c

        if self.image_size >= 128:
            d0 = self.down0_2(self.down0_1(h, t_emb), t_emb)  # 128x128, c
            h = self.pool0(d0)  # 64x64, c

        d1 = self.down1_2(self.down1_1(h, t_emb), t_emb)  # 64x64, c
        d2 = self.down2_2(self.down2_1(self.pool1(d1), t_emb), t_emb)  # 32x32, 2c
        d3 = self.down3_2(self.down3_attn(self.down3_1(self.pool2(d2), t_emb)), t_emb)  # 16x16, 4c

        m = self.mid2(self.mid_attn(self.mid1(self.pool3(d3), t_emb)), t_emb)  # 8x8, 4c

        u3 = self.up3(m)
        u3 = self.up3_2(self.up3_attn(self.up3_1(torch.cat([u3, d3], dim=1), t_emb)), t_emb)

        u2 = self.up2(u3)
        u2 = self.up2_2(self.up2_1(torch.cat([u2, d2], dim=1), t_emb), t_emb)

        u1 = self.up1(u2)
        u = self.up1_2(self.up1_1(torch.cat([u1, d1], dim=1), t_emb), t_emb)

        if self.image_size >= 128:
            u0 = self.up0(u)
            u = self.up0_2(self.up0_1(torch.cat([u0, d0], dim=1), t_emb), t_emb)

        if self.image_size == 256:
            u_256 = self.up_256(u)
            u = self.up_256_1(torch.cat([u_256, d_256], dim=1), t_emb)

        return self.out_conv(F.silu(self.out_norm(u)))


def dynamic_threshold(pred_x0: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Dynamic thresholding (Saharia et al., Imagen 2022) to curb oversaturation."""
    b = pred_x0.size(0)
    flat = pred_x0.abs().reshape(b, -1)
    s = torch.quantile(flat, percentile, dim=1).clamp(min=1.0)
    s = s.view(b, 1, 1, 1)
    return pred_x0.clamp(-s, s) / s


def make_beta_schedule(
    timesteps: int = 1000,
    schedule: str = "cosine",
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> torch.Tensor:
    """Create linear (Ho et al., 2020) or cosine (Nichol & Dhariwal, 2021) noise schedule."""
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    if schedule == "cosine":
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 1e-4, 0.999)
    raise ValueError(f"Unknown schedule: {schedule}")


class GaussianDiffusion(nn.Module):
    """DDPM training objective with both ancestral DDPM and accelerated DDIM samplers."""

    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        schedule: str = "cosine",
        min_snr_gamma: float = 5.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.min_snr_gamma = min_snr_gamma

        betas = make_beta_schedule(timesteps, schedule=schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float()
        )
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas).float())

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20).float())

        # Min-SNR-gamma loss weighting for epsilon-prediction (Hang et al., ICCV 2023)
        snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-8)
        if min_snr_gamma > 0.0:
            loss_weights = torch.clamp(snr, max=min_snr_gamma) / snr.clamp(min=1e-8)
        else:
            loss_weights = torch.ones_like(snr)
        self.register_buffer("loss_weights", loss_weights.float())

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        out = a.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ac * x_start + sqrt_om * noise

    def p_losses(self, x_start: torch.Tensor) -> torch.Tensor:
        """Epsilon-prediction MSE objective with optional Min-SNR-gamma weighting."""
        b = x_start.size(0)
        t = torch.randint(0, self.timesteps, (b,), device=x_start.device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise=noise)
        pred_noise = self.model(x_noisy, t)
        per_sample_mse = F.mse_loss(pred_noise, noise, reduction="none").mean(dim=(1, 2, 3))
        weights = self.loss_weights.gather(0, t)
        return (per_sample_mse * weights).mean()

    @torch.no_grad()
    def sample_ddpm(
        self,
        shape: Tuple[int, int, int, int],
        device: torch.device,
        model_override: Optional[nn.Module] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full T-step ancestral DDPM reverse process (sampling math strictly in float32)."""
        net = model_override if model_override is not None else self.model
        x = (torch.randn(shape, device=device) if noise is None else noise.to(device)).float()
        b = shape[0]

        for step in reversed(range(self.timesteps)):
            t = torch.full((b,), step, device=device, dtype=torch.long)
            pred_noise = net(x, t).float()

            with torch.amp.autocast("cuda", enabled=False):
                beta_t = self._extract(self.betas, t, x.shape)
                sqrt_om_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
                sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alphas, t, x.shape)

                model_mean = sqrt_recip_alpha_t * (x - beta_t / sqrt_om_t * pred_noise)
                if step == 0:
                    x = model_mean
                else:
                    post_var = self._extract(self.posterior_variance, t, x.shape)
                    x = model_mean + torch.sqrt(post_var) * torch.randn_like(x)
        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_ddim(
        self,
        shape: Tuple[int, int, int, int],
        device: torch.device,
        steps: int = 50,
        eta: float = 0.0,
        dynamic_thresh: bool = False,
        model_override: Optional[nn.Module] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Accelerated DDIM sampler (Song et al., 2020) with float32 update equations."""
        net = model_override if model_override is not None else self.model
        x = (torch.randn(shape, device=device) if noise is None else noise.to(device)).float()
        b = shape[0]

        # Spaced timesteps from T-1 down to 0, ending with t_prev = -1 for clean final x0
        times = torch.linspace(0, self.timesteps - 1, steps, device=device).long().tolist()
        times_desc = list(reversed(times))
        time_pairs = list(zip(times_desc, times_desc[1:] + [-1]))

        for t_cur, t_prev in time_pairs:
            t_tensor = torch.full((b,), t_cur, device=device, dtype=torch.long)
            pred_noise = net(x, t_tensor).float()

            with torch.amp.autocast("cuda", enabled=False):
                alpha_bar_t = self.alphas_cumprod[t_cur].clamp(min=1e-5)
                pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
                if dynamic_thresh:
                    pred_x0 = dynamic_threshold(pred_x0, percentile=0.995)
                else:
                    pred_x0 = pred_x0.clamp(-1.0, 1.0)

                if t_prev < 0:
                    x = pred_x0
                    continue

                alpha_bar_prev = self.alphas_cumprod[t_prev].clamp(min=1e-5)
                sigma = (
                    eta
                    * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                    * torch.sqrt((1.0 - alpha_bar_t / alpha_bar_prev).clamp(min=0.0))
                )
                dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma ** 2).clamp(min=0.0)) * pred_noise
                z = torch.randn_like(x) if eta > 0.0 else 0.0
                x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * z

        return x.clamp(-1.0, 1.0)
