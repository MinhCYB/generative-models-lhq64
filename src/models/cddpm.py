"""Conditional DDPM / DDIM with Classifier-Free Guidance (CFG) & Dynamic Thresholding."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ddpm import CompactUNet, make_beta_schedule
from src.semantic import NUM_CLASSES


def _dynamic_threshold(pred_x0: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Dynamic thresholding (Saharia et al., Imagen 2022) to prevent color oversaturation."""
    b = pred_x0.size(0)
    flat = pred_x0.abs().reshape(b, -1)
    s = torch.quantile(flat, percentile, dim=1).clamp(min=1.0)
    s = s.view(b, 1, 1, 1)
    return pred_x0.clamp(-s, s) / s


class ConditionalGaussianDiffusion(nn.Module):
    """Semantic-mask-conditioned DDPM/DDIM reusing CompactUNet(in_channels=3+8)."""

    def __init__(
        self,
        model: CompactUNet,
        timesteps: int = 1000,
        schedule: str = "cosine",
        min_snr_gamma: float = 5.0,
        p_uncond: float = 0.1,
    ) -> None:
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.min_snr_gamma = min_snr_gamma
        self.p_uncond = p_uncond

        betas = make_beta_schedule(timesteps, schedule=schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float()
        )

        snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-8)
        if min_snr_gamma > 0.0:
            loss_weights = torch.clamp(snr, max=min_snr_gamma) / snr.clamp(min=1e-8)
        else:
            loss_weights = torch.ones_like(snr)
        self.register_buffer("loss_weights", loss_weights.float())

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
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

    def p_losses(self, x_start: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Min-SNR-weighted epsilon-prediction loss with random CFG mask dropout."""
        b = x_start.size(0)
        t = torch.randint(0, self.timesteps, (b,), device=x_start.device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise=noise)

        # Randomly zero out semantic mask with probability p_uncond for CFG
        if self.p_uncond > 0.0:
            keep = (torch.rand(b, 1, 1, 1, device=x_start.device) >= self.p_uncond).to(mask.dtype)
            cond_mask = mask * keep
        else:
            cond_mask = mask

        pred_noise = self.model(torch.cat([x_noisy, cond_mask], dim=1), t)
        per_sample_mse = F.mse_loss(pred_noise, noise, reduction="none").mean(dim=(1, 2, 3))
        weights = self.loss_weights.gather(0, t)
        return (per_sample_mse * weights).mean()

    @torch.no_grad()
    def sample_ddim(
        self,
        mask: torch.Tensor,
        steps: int = 50,
        cfg_scale: float = 2.0,
        eta: float = 0.0,
        dynamic_thresh: bool = True,
        model_override: Optional[nn.Module] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """DDIM sampler with Classifier-Free Guidance and float32 update equations."""
        net = model_override if model_override is not None else self.model
        b, _, h, w = mask.shape
        device = mask.device
        x = (torch.randn((b, 3, h, w), device=device) if noise is None else noise.to(device)).float()
        zero_mask = torch.zeros_like(mask)

        times = torch.linspace(0, self.timesteps - 1, steps, device=device).long().tolist()
        times_desc = list(reversed(times))
        time_pairs = list(zip(times_desc, times_desc[1:] + [-1]))

        for t_cur, t_prev in time_pairs:
            t_tensor = torch.full((b,), t_cur, device=device, dtype=torch.long)
            if cfg_scale > 1.0:
                x_in = torch.cat([x, x], dim=0)
                m_in = torch.cat([mask, zero_mask], dim=0)
                t_in = torch.cat([t_tensor, t_tensor], dim=0)
                eps_all = net(torch.cat([x_in, m_in], dim=1), t_in).float()
                eps_cond, eps_uncond = eps_all.chunk(2, dim=0)
                pred_noise = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
            else:
                pred_noise = net(torch.cat([x, mask], dim=1), t_tensor).float()

            with torch.amp.autocast("cuda", enabled=False):
                alpha_bar_t = self.alphas_cumprod[t_cur].clamp(min=1e-5)
                pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
                if dynamic_thresh:
                    pred_x0 = _dynamic_threshold(pred_x0, percentile=0.995)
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


def build_conditional_ddpm(
    image_size: int = 256,
    base_channels: int = 64,
    num_classes: int = NUM_CLASSES,
    timesteps: int = 1000,
    schedule: str = "cosine",
    min_snr_gamma: float = 5.0,
    p_uncond: float = 0.1,
) -> ConditionalGaussianDiffusion:
    """Build CompactUNet(in=3+num_classes, out=3) wrapped in ConditionalGaussianDiffusion."""
    unet = CompactUNet(
        in_channels=3 + num_classes,
        out_channels=3,
        base_channels=base_channels,
        image_size=image_size,
    )
    return ConditionalGaussianDiffusion(
        model=unet,
        timesteps=timesteps,
        schedule=schedule,
        min_snr_gamma=min_snr_gamma,
        p_uncond=p_uncond,
    )
