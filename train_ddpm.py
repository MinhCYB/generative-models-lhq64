"""Training, DDPM/DDIM sampling, and noise interpolation script for DDPM on LHQ (64/128/256)."""

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.data import create_dataloader
from src.models import CompactUNet, GaussianDiffusion
from src.utils import (
    EMA,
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
    diffusion: GaussianDiffusion,
    ema_unet: torch.nn.Module,
    out_dir: Path,
    image_size: int,
    num_gen: int,
    gen_batch_size: int,
    sampler: str,
    sample_steps: int,
    ddim_eta: float,
    device: torch.device,
    seed: int,
    train_seconds: float,
    peak_vram_mb: float,
    use_amp: bool,
    dynamic_thresh: bool = False,
) -> None:
    """Generate PNG samples with DDPM or DDIM, noise interpolation grid, and timing stats."""
    ema_unet.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    def _sample_batch(b_size: int, noise: torch.Tensor | None = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=use_amp):
            if sampler == "ddpm":
                return diffusion.sample_ddpm(
                    (b_size, 3, image_size, image_size), device, model_override=ema_unet, noise=noise
                )
            return diffusion.sample_ddim(
                (b_size, 3, image_size, image_size),
                device,
                steps=sample_steps,
                eta=ddim_eta,
                dynamic_thresh=dynamic_thresh,
                model_override=ema_unet,
                noise=noise,
            )

    # Warm-up pass
    _ = _sample_batch(min(gen_batch_size, 8))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    grid_chunks = []
    grid_count = 0
    pbar = tqdm(total=num_gen, desc=f"Sampling ({sampler}-{sample_steps})")
    while saved < num_gen:
        cur_b = min(gen_batch_size, num_gen - saved)
        imgs = _sample_batch(cur_b)
        if grid_count < 64:
            need = min(cur_b, 64 - grid_count)
            grid_chunks.append(imgs[:need].cpu())
            grid_count += need
        saved = save_individual_pngs(imgs, gen_dir, start_idx=saved)
        pbar.update(cur_b)
    pbar.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0

    if grid_chunks:
        save_image_grid(torch.cat(grid_chunks, dim=0), out_dir / "samples_final_8x8.png", nrow=8)

    # Deterministic DDIM noise SLERP interpolation (8 pairs x 8 steps)
    z_a = torch.randn(8, 3, image_size, image_size, device=device)
    z_b = torch.randn(8, 3, image_size, image_size, device=device)
    interp_rows = []
    for i in range(8):
        noises = torch.stack([slerp(z_a[i], z_b[i], t / 7.0) for t in range(8)], dim=0)
        with torch.amp.autocast("cuda", enabled=use_amp):
            imgs = diffusion.sample_ddim(
                (8, 3, image_size, image_size),
                device,
                steps=min(sample_steps, 50),
                eta=0.0,
                dynamic_thresh=dynamic_thresh,
                model_override=ema_unet,
                noise=noises,
            )
        interp_rows.append(imgs.cpu())
    save_image_grid(torch.cat(interp_rows, dim=0), out_dir / "interpolation_8x8.png", nrow=8)

    stats = {
        "model": f"DDPM ({sampler.upper()}-{diffusion.timesteps if sampler == 'ddpm' else sample_steps})",
        "params": count_parameters(diffusion.model),
        "sampler": sampler,
        "sample_steps": diffusion.timesteps if sampler == "ddpm" else sample_steps,
        "dynamic_thresh": dynamic_thresh,
        "seed": seed,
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
    print(f"[DDPM] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact DDPM on LHQ (64/128/256).")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--out_dir", type=str, default="outputs/ddpm")
    parser.add_argument("--image_size", type=int, default=256, choices=[64, 128, 256])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--min_snr_gamma", type=float, default=5.0, help="Min-SNR-gamma weight (0 disables)")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument(
        "--dynamic_thresh",
        action="store_true",
        help="Use Imagen dynamic thresholding (p=0.995) instead of static clamp(-1, 1) during DDIM sampling",
    )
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
    use_amp = args.amp and device.type == "cuda"
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    unet = CompactUNet(
        in_channels=3,
        out_channels=3,
        base_channels=args.base_channels,
        image_size=args.image_size,
    ).to(device)
    diffusion = GaussianDiffusion(
        unet,
        timesteps=args.timesteps,
        schedule=args.schedule,
        min_snr_gamma=args.min_snr_gamma,
    ).to(device)
    ema = EMA(unet, decay=args.ema_decay)

    print(f"[DDPM] UNet trainable params: {count_parameters(unet):,} | Image: {args.image_size}x{args.image_size} | Device: {device}")

    if args.eval_only:
        ckpt_path = args.checkpoint or str(ckpt_dir / "latest.pt")
        state = torch.load(ckpt_path, map_location=device)
        unet.load_state_dict(state["unet"])
        if "ema" in state:
            ema.load_state_dict(state["ema"])
        else:
            ema.shadow.load_state_dict(state["unet"])
        generate_samples_and_benchmark(
            diffusion,
            ema.shadow,
            out_dir,
            args.image_size,
            args.num_gen,
            args.gen_batch_size,
            args.sampler,
            args.sample_steps,
            args.ddim_eta,
            device,
            args.seed,
            train_seconds=state.get("train_seconds", 0.0),
            peak_vram_mb=state.get("peak_vram_mb", 0.0),
            use_amp=use_amp,
            dynamic_thresh=args.dynamic_thresh,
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

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logger = ExperimentLogger(out_dir, "ddpm", vars(args), args.wandb_project or None)

    start_epoch = 1
    total_train_seconds = 0.0
    fixed_noise = torch.randn(64, 3, args.image_size, args.image_size, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        unet.load_state_dict(ckpt["unet"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[DDPM] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        unet.train()
        total_loss = 0.0
        n_batches = 0

        optimizer.zero_grad(set_to_none=True)
        for step_idx, imgs in enumerate(tqdm(train_loader, desc=f"DDPM Ep {epoch}/{args.epochs}", leave=False)):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = diffusion.p_losses(imgs) / args.grad_accum

            scaler.scale(loss).backward()

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(unet)

            total_loss += loss.item() * args.grad_accum
            n_batches += 1

        total_train_seconds += time.perf_counter() - t_ep
        avg_loss = total_loss / max(n_batches, 1)
        logger.log_scalars({"train/mse_loss": avg_loss}, step=epoch)
        print(f"Epoch {epoch:03d} | mse_loss={avg_loss:.5f}")

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        )
        ckpt_payload = {
            "epoch": epoch,
            "unet": unet.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_seconds": total_train_seconds,
            "peak_vram_mb": peak_vram_mb,
            "args": vars(args),
        }
        torch.save(ckpt_payload, ckpt_dir / "latest.pt")

        if epoch % 15 == 0 or epoch == args.epochs:
            prog_chunks = []
            for start in range(0, 64, args.gen_batch_size):
                end = min(start + args.gen_batch_size, 64)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    chunk = diffusion.sample_ddim(
                        (end - start, 3, args.image_size, args.image_size),
                        device,
                        steps=50,
                        eta=0.0,
                        model_override=ema.shadow,
                        noise=fixed_noise[start:end],
                    )
                prog_chunks.append(chunk.cpu())
            save_image_grid(
                torch.cat(prog_chunks, dim=0), out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=8
            )

    logger.close()
    generate_samples_and_benchmark(
        diffusion,
        ema.shadow,
        out_dir,
        args.image_size,
        args.num_gen,
        args.gen_batch_size,
        args.sampler,
        args.sample_steps,
        args.ddim_eta,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=peak_vram_mb,
        use_amp=use_amp,
        dynamic_thresh=args.dynamic_thresh,
    )


if __name__ == "__main__":
    main()
