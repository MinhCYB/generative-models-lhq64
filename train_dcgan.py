"""Training, sampling, and latent interpolation script for DCGAN (64/128/256).

Uses Hinge Loss + TTUR (lr_d > lr_g) with Spectral Normalization for sharp,
stable landscape generation without BatchNorm/EMA fogging.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.data import create_dataloader
from src.models import DCGANDiscriminator, DCGANGenerator
from src.utils import (
    ExperimentLogger,
    count_parameters,
    get_device,
    save_image_grid,
    save_individual_pngs,
    save_json,
    seed_everything,
    slerp,
)


@torch.no_grad()
def generate_samples_and_benchmark(
    gen: DCGANGenerator,
    disc_params: int,
    out_dir: Path,
    num_gen: int,
    gen_batch_size: int,
    device: torch.device,
    seed: int,
    train_seconds: float,
    peak_vram_mb: float,
) -> None:
    """Generate PNG samples, latent interpolation grid, and record timing stats."""
    gen.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    _ = gen.sample(min(gen_batch_size, 16), device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    first_grid = None
    while saved < num_gen:
        cur_b = min(gen_batch_size, num_gen - saved)
        imgs = gen.sample(cur_b, device)
        if first_grid is None and cur_b >= 64:
            first_grid = imgs[:64].cpu()
        saved = save_individual_pngs(imgs, gen_dir, start_idx=saved)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0

    if first_grid is not None:
        save_image_grid(first_grid, out_dir / "samples_final_8x8.png", nrow=8)

    # Latent space SLERP interpolation (8 pairs x 8 steps)
    z_a = torch.randn(8, gen.latent_dim, device=device)
    z_b = torch.randn(8, gen.latent_dim, device=device)
    interp_rows = []
    for i in range(8):
        zs = torch.stack([slerp(z_a[i], z_b[i], t / 7.0) for t in range(8)], dim=0)
        interp_rows.append(gen(zs).cpu())
    save_image_grid(torch.cat(interp_rows, dim=0), out_dir / "interpolation_8x8.png", nrow=8)

    gen_params = count_parameters(gen, trainable_only=False)
    stats = {
        "model": "DCGAN",
        "image_size": gen.image_size,
        "params": gen_params + disc_params,
        "generator_params": gen_params,
        "discriminator_params": disc_params,
        "num_gen": num_gen,
        "gen_batch_size": gen_batch_size,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gen_seconds": round(gen_seconds, 4),
        "ms_per_image": round((gen_seconds / max(num_gen, 1)) * 1000.0, 4),
        "images_per_sec": round(num_gen / max(gen_seconds, 1e-8), 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    save_json(stats, out_dir / "sampling_stats.json")
    print(f"[DCGAN] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DCGAN on LHQ (64/128/256).")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--out_dir", type=str, default="outputs/dcgan")
    parser.add_argument("--image_size", type=int, default=256, choices=[64, 128, 256])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr_g", type=float, default=1e-4, help="Generator LR (TTUR)")
    parser.add_argument("--lr_d", type=float, default=4e-4, help="Discriminator LR (TTUR)")
    parser.add_argument("--beta1", type=float, default=0.0)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--loss_type", choices=["hinge", "bce"], default="hinge")
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--spectral_norm", action="store_true")
    parser.add_argument("--real_label_smooth", type=float, default=0.9)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--num_gen", type=int, default=4000)
    parser.add_argument("--gen_batch_size", type=int, default=64)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gen = DCGANGenerator(
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        out_channels=3,
        image_size=args.image_size,
    ).to(device)
    disc = DCGANDiscriminator(
        in_channels=3,
        base_channels=args.base_channels,
        use_spectral_norm=args.spectral_norm,
        image_size=args.image_size,
    ).to(device)

    disc_params = count_parameters(disc)
    print(
        f"[DCGAN] G params: {count_parameters(gen):,} | D params: {disc_params:,} "
        f"| Image: {args.image_size}x{args.image_size} | Loss: {args.loss_type} | Device: {device}"
    )

    if args.eval_only:
        ckpt_path = args.checkpoint or str(ckpt_dir / "latest.pt")
        state = torch.load(ckpt_path, map_location=device)
        gen.load_state_dict(state["gen"])
        generate_samples_and_benchmark(
            gen,
            disc_params,
            out_dir,
            args.num_gen,
            args.gen_batch_size,
            device,
            args.seed,
            train_seconds=state.get("train_seconds", 0.0),
            peak_vram_mb=state.get("peak_vram_mb", 0.0),
        )
        return

    train_loader = create_dataloader(
        str(Path(args.data_dir) / "train"),
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=True,
        horizontal_flip=True,
        num_workers=args.num_workers,
    )

    bce = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))
    use_amp = args.amp and device.type == "cuda"
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    logger = ExperimentLogger(out_dir, f"dcgan_{args.image_size}", vars(args), args.wandb_project or None)

    start_epoch = 1
    total_train_seconds = 0.0
    fixed_z = torch.randn(64, args.latent_dim, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        gen.load_state_dict(ckpt["gen"])
        disc.load_state_dict(ckpt["disc"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        start_epoch = ckpt["epoch"] + 1
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[DCGAN] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        gen.train()
        disc.train()
        sum_loss_d = sum_loss_g = sum_d_real = sum_d_fake = 0.0
        n_batches = 0

        for real_imgs in tqdm(train_loader, desc=f"DCGAN Ep {epoch}/{args.epochs}", leave=False):
            real_imgs = real_imgs.to(device, non_blocking=True)
            b = real_imgs.size(0)

            # 1) Update Discriminator
            opt_d.zero_grad(set_to_none=True)
            z = torch.randn(b, args.latent_dim, device=device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                fake_imgs = gen(z)
                logits_real = disc(real_imgs)
                logits_fake = disc(fake_imgs.detach())
                if args.loss_type == "hinge":
                    loss_d = F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean()
                else:
                    real_targets = torch.full((b,), args.real_label_smooth, device=device)
                    fake_targets = torch.zeros(b, device=device)
                    loss_d = bce(logits_real, real_targets) + bce(logits_fake, fake_targets)

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # 2) Update Generator
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_fake_for_g = disc(fake_imgs)
                if args.loss_type == "hinge":
                    loss_g = -logits_fake_for_g.mean()
                else:
                    gen_targets = torch.ones(b, device=device)
                    loss_g = bce(logits_fake_for_g, gen_targets)

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            sum_loss_d += loss_d.item()
            sum_loss_g += loss_g.item()
            sum_d_real += logits_real.mean().item()
            sum_d_fake += logits_fake.mean().item()
            n_batches += 1

        total_train_seconds += time.perf_counter() - t_ep
        metrics = {
            "train/loss_d": sum_loss_d / max(n_batches, 1),
            "train/loss_g": sum_loss_g / max(n_batches, 1),
            "train/logit_real": sum_d_real / max(n_batches, 1),
            "train/logit_fake": sum_d_fake / max(n_batches, 1),
        }
        logger.log_scalars(metrics, step=epoch)
        print(
            f"Epoch {epoch:03d} | loss_D={metrics['train/loss_d']:.3f} "
            f"| loss_G={metrics['train/loss_g']:.3f} "
            f"| real={metrics['train/logit_real']:.2f} fake={metrics['train/logit_fake']:.2f}"
        )

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        )
        ckpt_payload = {
            "epoch": epoch,
            "gen": gen.state_dict(),
            "disc": disc.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "train_seconds": total_train_seconds,
            "peak_vram_mb": peak_vram_mb,
            "args": vars(args),
        }
        torch.save(ckpt_payload, ckpt_dir / "latest.pt")

        if epoch % 10 == 0 or epoch == args.epochs:
            gen.eval()
            samples = gen.sample(64, device, z=fixed_z)
            save_image_grid(samples, out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=8)

    logger.close()
    generate_samples_and_benchmark(
        gen,
        disc_params,
        out_dir,
        args.num_gen,
        args.gen_batch_size,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=peak_vram_mb,
    )


if __name__ == "__main__":
    main()
