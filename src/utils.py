"""Shared training, logging, checkpointing, EMA, and image export utilities."""

import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Return total number of parameters (trainable only by default)."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dictionary to a UTF-8 JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def tensor_to_uint8_images(tensors: torch.Tensor) -> np.ndarray:
    """Convert a batch of [-1, 1] NCHW tensors to uint8 [0, 255] NHWC numpy arrays."""
    imgs = tensors.detach().cpu().float().clamp(-1.0, 1.0)
    imgs = (imgs + 1.0) * 0.5
    imgs = (imgs * 255.0).round().clamp(0, 255).to(torch.uint8)
    return imgs.permute(0, 2, 3, 1).numpy()


def save_image_grid(tensors: torch.Tensor, path: str | Path, nrow: int = 8) -> None:
    """Save a batch of [-1, 1] tensors as a single PNG image grid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = tensors.detach().cpu().float().clamp(-1.0, 1.0)
    imgs = (imgs + 1.0) * 0.5
    grid = make_grid(imgs, nrow=nrow, padding=2)
    grid_np = (grid * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    Image.fromarray(grid_np).save(path)


def save_individual_pngs(
    tensors: torch.Tensor,
    out_dir: str | Path,
    start_idx: int = 0,
) -> int:
    """Save each image in a [-1, 1] batch as a lossless uint8 PNG file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np_imgs = tensor_to_uint8_images(tensors)
    for offset, arr in enumerate(np_imgs):
        idx = start_idx + offset
        Image.fromarray(arr).save(out_dir / f"{idx:06d}.png")
    return start_idx + len(np_imgs)


def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation between two latent vectors/tensors."""
    flat0 = v0.reshape(-1)
    flat1 = v1.reshape(-1)
    dot = torch.sum(
        (flat0 / (flat0.norm() + 1e-8)) * (flat1 / (flat1.norm() + 1e-8))
    ).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if sin_omega.abs() < 1e-5:
        return (1.0 - t) * v0 + t * v1
    c0 = torch.sin((1.0 - t) * omega) / sin_omega
    c1 = torch.sin(t * omega) / sin_omega
    return c0 * v0 + c1 * v1


class EMA:
    """Exponential Moving Average with automatic warmup (prevents stale init weights)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        # Warmup decay from ~0.18 -> self.decay so early steps track the live model
        cur_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.data.mul_(cur_decay).add_(model_p.data, alpha=1.0 - cur_decay)
        for ema_b, model_b in zip(self.shadow.buffers(), model.buffers()):
            ema_b.copy_(model_b)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = state["decay"]
        self.num_updates = state.get("num_updates", 0)
        self.shadow.load_state_dict(state["shadow"])


class ExperimentLogger:
    """Unified logger writing to JSONL, TensorBoard, and optionally Weights & Biases."""

    def __init__(
        self,
        out_dir: str | Path,
        run_name: str,
        config: Dict[str, Any],
        wandb_project: Optional[str] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "train_log.jsonl"
        self.tb_writer = None
        self.wandb_run = None

        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb_writer = SummaryWriter(log_dir=str(self.out_dir / "tb_logs"))
        except Exception:
            self.tb_writer = None

        if wandb_project:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=config,
                    dir=str(self.out_dir),
                )
            except Exception as exc:
                print(f"[Warn] Could not initialize W&B ({exc}); continuing with TensorBoard/JSONL.")

    def log_scalars(self, metrics: Dict[str, float], step: int) -> None:
        record = {"step": step, **metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, step)

        if self.wandb_run is not None:
            import wandb

            wandb.log(metrics, step=step)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
