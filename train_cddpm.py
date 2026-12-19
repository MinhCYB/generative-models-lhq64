"""Training & CFG-DDIM sampling script for Conditional DDPM (cDDPM) on LHQ 256x256."""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from src.data_cond import create_cond_dataloader
from src.models import ConditionalGaussianDiffusion, build_conditional_ddpm
from src.semantic import onehot_to_rgb_tensor
from src.utils import (
    EMA,
    ExperimentLogger,
    count_parameters,
    get_device,
    save_image_grid,
    save_json,
    seed_everything,
    tensor_to_uint8_images,
)


@torch.no_grad()
def evaluate_and_export(
    diffusion: ConditionalGaussianDiffusion,
    ema_unet: torch.nn.Module,
    test_loader,
    out_dir: Path,
    sample_steps: int,
    cfg_scale: float,
    device: torch.device,
    seed: int,
    train_seconds: float,
    peak_vram_mb: float,
    use_amp: bool,
    dynamic_thresh: bool = True,
    num_mm_masks: int = 50,
    mm_seeds: int = 5,
    max_test_gen: int = 4000,
) -> None:
    """Generate aligned PNGs for test masks, comparison grid, multimodal samples, and timing."""
    ema_unet.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    mm_dir = out_dir / "multimodal"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mm_dir.mkdir(parents=True, exist_ok=True)

    def _sample(m_oh: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=use_amp):
            return diffusion.sample_ddim(
                m_oh,
                steps=sample_steps,
                cfg_scale=cfg_scale,
                eta=0.0,
                dynamic_thresh=dynamic_thresh,
                model_override=ema_unet,
            )

    # Warm-up
    sample_batch = next(iter(test_loader))
    _ = _sample(sample_batch[1][: min(4, sample_batch[1].size(0))].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    comp_rows = []
    mm_masks_saved = 0
    mm_grid_rows = []

    pbar = tqdm(total=max_test_gen, desc=f"[cDDPM] Sampling (DDIM-{sample_steps}, CFG={cfg_scale})")
    for real_imgs, mask_oh, _ in test_loader:
        if saved >= max_test_gen:
            break
        b = min(mask_oh.size(0), max_test_gen - saved)
        real_imgs = real_imgs[:b]
        mask_oh = mask_oh[:b].to(device, non_blocking=True)

        gen_imgs = _sample(mask_oh)
        np_imgs = tensor_to_uint8_images(gen_imgs)

        for i in range(b):
            idx = saved + i
            Image.fromarray(np_imgs[i]).save(gen_dir / f"{idx:06d}.png")

        if len(comp_rows) < 8:
            take = min(8 - len(comp_rows), b)
            m_rgb = onehot_to_rgb_tensor(mask_oh[:take])
            for k in range(take):
                comp_rows.extend([m_rgb[k], real_imgs[k].cpu(), gen_imgs[k].cpu()])

        if mm_masks_saved < num_mm_masks:
            take_mm = min(num_mm_masks - mm_masks_saved, b)
            m_sub = mask_oh[:take_mm]
            seed_outputs = []
            for s_idx in range(mm_seeds):
                torch.manual_seed(seed + 1000 * s_idx + mm_masks_saved)
                g_s = _sample(m_sub)
                seed_outputs.append(g_s.cpu())
                np_s = tensor_to_uint8_images(g_s)
                for j in range(take_mm):
                    Image.fromarray(np_s[j]).save(mm_dir / f"{mm_masks_saved + j:06d}_s{s_idx}.png")
            if len(mm_grid_rows) < 8 * (1 + mm_seeds):
                m_rgb_sub = onehot_to_rgb_tensor(m_sub)
                for j in range(take_mm):
                    if len(mm_grid_rows) >= 8 * (1 + mm_seeds):
                        break
                    mm_grid_rows.append(m_rgb_sub[j])
                    for s_idx in range(mm_seeds):
                        mm_grid_rows.append(seed_outputs[s_idx][j])
            mm_masks_saved += take_mm

        saved += b
        pbar.update(b)
    pbar.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0

    if comp_rows:
        save_image_grid(torch.stack(comp_rows, dim=0), out_dir / "comparison_8x3.png", nrow=3)
    if mm_grid_rows:
        save_image_grid(
            torch.stack(mm_grid_rows, dim=0), out_dir / "multimodal_8x6.png", nrow=1 + mm_seeds
        )

    stats = {
        "model": f"ConditionalDDPM (DDIM-{sample_steps}, CFG={cfg_scale}, DT={'on' if dynamic_thresh else 'off'})",
        "image_size": diffusion.model.image_size,
        "params": count_parameters(diffusion.model),
        "sample_steps": sample_steps,
        "cfg_scale": cfg_scale,
        "dynamic_thresh": dynamic_thresh,
        "seed": seed,
        "num_gen": saved,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gen_seconds": round(gen_seconds, 4),
        "ms_per_image": round((gen_seconds / max(saved, 1)) * 1000.0, 4),
        "images_per_sec": round(saved / max(gen_seconds, 1e-8), 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    save_json(stats, out_dir / "sampling_stats.json")
    print(f"[cDDPM] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Conditional DDPM on LHQ + 8-class masks.")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--mask_dir", type=str, default="data/lhq256_15k_masks")
    parser.add_argument("--out_dir", type=str, default="outputs_cond/cddpm")
    parser.add_argument("--image_size", type=int, default=256, choices=[128, 256])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--gen_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--min_snr_gamma", type=float, default=5.0)
    parser.add_argument("--p_uncond", type=float, default=0.1, help="CFG mask drop probability")
    parser.add_argument("--cfg_scale", type=float, default=2.0)
    parser.add_argument(
        "--no_dynamic_thresh",
        action="store_true",
        help="Disable Imagen dynamic thresholding and use static clamp(-1, 1) during CFG DDIM sampling",
    )
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_test_gen", type=int, default=4000)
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

    diffusion = build_conditional_ddpm(
        image_size=args.image_size,
        base_channels=args.base_channels,
        timesteps=args.timesteps,
        schedule=args.schedule,
        min_snr_gamma=args.min_snr_gamma,
        p_uncond=args.p_uncond,
    ).to(device)
    unet = diffusion.model
    ema = EMA(unet, decay=args.ema_decay)

    print(
        f"[cDDPM] UNet params: {count_parameters(unet):,} | Image: {args.image_size}x{args.image_size} "
        f"| CFG p_uncond={args.p_uncond} | Device: {device}"
    )

    test_loader = create_cond_dataloader(
        str(Path(args.data_dir) / "test"),
        str(Path(args.mask_dir) / "test"),
        image_size=args.image_size,
        batch_size=args.gen_batch_size,
        shuffle=False,
        horizontal_flip=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    if args.eval_only:
        ckpt_path = args.checkpoint or str(ckpt_dir / "latest.pt")
        state = torch.load(ckpt_path, map_location=device)
        unet.load_state_dict(state["unet"])
        if "ema" in state:
            ema.load_state_dict(state["ema"])
        else:
            ema.shadow.load_state_dict(state["unet"])
        evaluate_and_export(
            diffusion,
            ema.shadow,
            test_loader,
            out_dir,
            args.sample_steps,
            args.cfg_scale,
            device,
            args.seed,
            train_seconds=state.get("train_seconds", 0.0),
            peak_vram_mb=state.get("peak_vram_mb", 0.0),
            use_amp=use_amp,
            dynamic_thresh=not args.no_dynamic_thresh,
            max_test_gen=args.max_test_gen,
        )
        return

    train_loader = create_cond_dataloader(
        str(Path(args.data_dir) / "train"),
        str(Path(args.mask_dir) / "train"),
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=True,
        horizontal_flip=True,
        num_workers=args.num_workers,
    )
    val_loader = create_cond_dataloader(
        str(Path(args.data_dir) / "val"),
        str(Path(args.mask_dir) / "val"),
        image_size=args.image_size,
        batch_size=8,
        shuffle=False,
        horizontal_flip=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logger = ExperimentLogger(out_dir, f"cddpm_{args.image_size}", vars(args), args.wandb_project or None)

    start_epoch = 1
    total_train_seconds = 0.0
    fixed_val_imgs, fixed_val_masks, _ = next(iter(val_loader))
    fixed_val_imgs = fixed_val_imgs[:8]
    fixed_val_masks = fixed_val_masks[:8].to(device)
    fixed_noise = torch.randn(8, 3, args.image_size, args.image_size, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        unet.load_state_dict(ckpt["unet"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[cDDPM] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        unet.train()
        total_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (imgs, masks, _) in enumerate(
            tqdm(train_loader, desc=f"cDDPM Ep {epoch}/{args.epochs}", leave=False)
        ):
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = diffusion.p_losses(imgs, masks) / args.grad_accum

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
            with torch.amp.autocast("cuda", enabled=use_amp):
                gen_v = diffusion.sample_ddim(
                    fixed_val_masks,
                    steps=args.sample_steps,
                    cfg_scale=args.cfg_scale,
                    eta=0.0,
                    dynamic_thresh=True,
                    model_override=ema.shadow,
                    noise=fixed_noise,
                ).cpu()
            m_rgb = onehot_to_rgb_tensor(fixed_val_masks)
            rows = []
            for k in range(8):
                rows.extend([m_rgb[k], fixed_val_imgs[k], gen_v[k]])
            save_image_grid(torch.stack(rows, dim=0), out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=3)

    logger.close()
    evaluate_and_export(
        diffusion,
        ema.shadow,
        test_loader,
        out_dir,
        args.sample_steps,
        args.cfg_scale,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=peak_vram_mb,
        use_amp=use_amp,
        dynamic_thresh=not args.no_dynamic_thresh,
        max_test_gen=args.max_test_gen,
    )


if __name__ == "__main__":
    main()
