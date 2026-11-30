"""Training, sampling, and latent interpolation script for Conv-VAE on LHQ 64x64."""

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.data import create_dataloader
from src.models import ConvVAE, vae_loss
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
    model: ConvVAE,
    out_dir: Path,
    num_gen: int,
    gen_batch_size: int,
    device: torch.device,
    seed: int,
    train_seconds: float,
    peak_vram_mb: float,
) -> None:
    """Generate PNG samples, latent interpolation grid, and record timing stats."""
    model.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    # Warm-up pass for accurate GPU timing
    _ = model.sample(min(gen_batch_size, 16), device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    first_grid = None
    while saved < num_gen:
        cur_b = min(gen_batch_size, num_gen - saved)
        imgs = model.sample(cur_b, device)
        if first_grid is None and cur_b >= 64:
            first_grid = imgs[:64].cpu()
        saved = save_individual_pngs(imgs, gen_dir, start_idx=saved)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0

    if first_grid is not None:
        save_image_grid(first_grid, out_dir / "samples_final_8x8.png", nrow=8)

    # Latent space SLERP interpolation (8 pairs x 8 steps)
    z_a = torch.randn(8, model.latent_dim, device=device)
    z_b = torch.randn(8, model.latent_dim, device=device)
    interp_rows = []
    for i in range(8):
        zs = torch.stack([slerp(z_a[i], z_b[i], t / 7.0) for t in range(8)], dim=0)
        interp_rows.append(model.decode(zs).cpu())
    save_image_grid(torch.cat(interp_rows, dim=0), out_dir / "interpolation_8x8.png", nrow=8)

    stats = {
        "model": "ConvVAE",
        "params": count_parameters(model),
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
    print(f"[VAE] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Conv-VAE on LHQ 64x64.")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--out_dir", type=str, default="outputs/vae")
    parser.add_argument("--image_size", type=int, default=256, choices=[64, 128, 256])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--beta", type=float, default=1.0, help="KL weight for Beta-VAE ablation")
    parser.add_argument("--kl_warmup_epochs", type=int, default=10)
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

    model = ConvVAE(
        in_channels=3,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        image_size=args.image_size,
    ).to(device)
    print(f"[VAE] Trainable params: {count_parameters(model):,} | Device: {device}")

    if args.eval_only:
        ckpt_path = args.checkpoint or str(ckpt_dir / "best.pt")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        generate_samples_and_benchmark(
            model,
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
    val_loader = create_dataloader(
        str(Path(args.data_dir) / "val"),
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=False,
        horizontal_flip=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    logger = ExperimentLogger(out_dir, f"vae_beta{args.beta}", vars(args), args.wandb_project or None)

    start_epoch = 1
    best_val_loss = float("inf")
    total_train_seconds = 0.0
    fixed_z = torch.randn(64, args.latent_dim, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[VAE] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        cur_beta = args.beta * min(1.0, epoch / max(args.kl_warmup_epochs, 1))

        tr_total = tr_recon = tr_kl = 0.0
        n_batches = 0
        for imgs in tqdm(train_loader, desc=f"VAE Ep {epoch}/{args.epochs}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                recon, mu, logvar = model(imgs)
                loss, r_loss, k_loss = vae_loss(recon, imgs, mu, logvar, beta=cur_beta)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_total += loss.item()
            tr_recon += r_loss.item()
            tr_kl += k_loss.item()
            n_batches += 1

        total_train_seconds += time.perf_counter() - t_ep

        # Validation pass
        model.eval()
        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for imgs in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                recon, mu, logvar = model(imgs)
                loss, _, _ = vae_loss(recon, imgs, mu, logvar, beta=args.beta)
                val_total += loss.item()
                val_batches += 1

        val_loss = val_total / max(val_batches, 1)
        metrics = {
            "train/total_loss": tr_total / max(n_batches, 1),
            "train/recon_loss": tr_recon / max(n_batches, 1),
            "train/kl_loss": tr_kl / max(n_batches, 1),
            "train/beta": cur_beta,
            "val/total_loss": val_loss,
        }
        logger.log_scalars(metrics, step=epoch)
        print(
            f"Epoch {epoch:03d} | train_loss={metrics['train/total_loss']:.2f} "
            f"(recon={metrics['train/recon_loss']:.2f}, kl={metrics['train/kl_loss']:.2f}) "
            f"| val_loss={val_loss:.2f}"
        )

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        )
        ckpt_payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": min(best_val_loss, val_loss),
            "train_seconds": total_train_seconds,
            "peak_vram_mb": peak_vram_mb,
            "args": vars(args),
        }
        torch.save(ckpt_payload, ckpt_dir / "latest.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt_payload, ckpt_dir / "best.pt")

        if epoch % 10 == 0 or epoch == args.epochs:
            samples = model.sample(64, device, z=fixed_z)
            save_image_grid(samples, out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=8)

    logger.close()

    # Load best checkpoint and generate standardized samples for eval.py
    best_state = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_state["model"])
    generate_samples_and_benchmark(
        model,
        out_dir,
        args.num_gen,
        args.gen_batch_size,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=best_state.get("peak_vram_mb", 0.0),
    )


if __name__ == "__main__":
    main()
