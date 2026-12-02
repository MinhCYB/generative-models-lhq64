"""Training & conditional sampling script for Conditional Conv-VAE (cVAE) on LHQ 256x256."""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from src.data_cond import create_cond_dataloader
from src.models import ConditionalConvVAE, vae_loss
from src.semantic import onehot_to_rgb_tensor
from src.utils import (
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
    model: ConditionalConvVAE,
    test_loader,
    out_dir: Path,
    device: torch.device,
    seed: int,
    train_seconds: float,
    peak_vram_mb: float,
    num_mm_masks: int = 50,
    mm_seeds: int = 5,
    max_test_gen: int = 4000,
) -> None:
    """Generate aligned PNGs for test masks, comparison grid, multimodal samples, and timing."""
    model.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    mm_dir = out_dir / "multimodal"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mm_dir.mkdir(parents=True, exist_ok=True)

    # Warm-up
    sample_batch = next(iter(test_loader))
    _ = model.sample(sample_batch[1][: min(8, sample_batch[1].size(0))].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    comp_rows = []
    mm_masks_saved = 0
    mm_grid_rows = []

    for real_imgs, mask_oh, _ in tqdm(test_loader, desc="[cVAE] Generating test samples"):
        if saved >= max_test_gen:
            break
        b = min(mask_oh.size(0), max_test_gen - saved)
        real_imgs = real_imgs[:b]
        mask_oh = mask_oh[:b].to(device, non_blocking=True)

        gen_imgs = model.sample(mask_oh)
        np_imgs = tensor_to_uint8_images(gen_imgs)

        for i in range(b):
            idx = saved + i
            Image.fromarray(np_imgs[i]).save(gen_dir / f"{idx:06d}.png")

        if len(comp_rows) < 8:
            take = min(8 - len(comp_rows), b)
            m_rgb = onehot_to_rgb_tensor(mask_oh[:take])
            for k in range(take):
                comp_rows.extend([m_rgb[k], real_imgs[k].cpu(), gen_imgs[k].cpu()])

        # Multi-modal diversity: 5 seeds per mask for first num_mm_masks masks
        if mm_masks_saved < num_mm_masks:
            take_mm = min(num_mm_masks - mm_masks_saved, b)
            m_sub = mask_oh[:take_mm]
            seed_outputs = []
            for s_idx in range(mm_seeds):
                torch.manual_seed(seed + 1000 * s_idx + mm_masks_saved)
                g_s = model.sample(m_sub)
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
        "model": "ConditionalConvVAE",
        "image_size": model.image_size,
        "params": count_parameters(model),
        "num_gen": saved,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gen_seconds": round(gen_seconds, 4),
        "ms_per_image": round((gen_seconds / max(saved, 1)) * 1000.0, 4),
        "images_per_sec": round(saved / max(gen_seconds, 1e-8), 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    save_json(stats, out_dir / "sampling_stats.json")
    print(f"[cVAE] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Conditional Conv-VAE on LHQ + 8-class masks.")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--mask_dir", type=str, default="data/lhq256_15k_masks")
    parser.add_argument("--out_dir", type=str, default="outputs_cond/cvae")
    parser.add_argument("--image_size", type=int, default=256, choices=[128, 256])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--kl_warmup_epochs", type=int, default=10)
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
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = ConditionalConvVAE(
        in_channels=3,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        image_size=args.image_size,
    ).to(device)
    print(f"[cVAE] Trainable params: {count_parameters(model):,} | Image: {args.image_size}x{args.image_size} | Device: {device}")

    test_loader = create_cond_dataloader(
        str(Path(args.data_dir) / "test"),
        str(Path(args.mask_dir) / "test"),
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=False,
        horizontal_flip=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    if args.eval_only:
        ckpt_path = args.checkpoint or str(ckpt_dir / "best.pt")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        evaluate_and_export(
            model,
            test_loader,
            out_dir,
            device,
            args.seed,
            train_seconds=state.get("train_seconds", 0.0),
            peak_vram_mb=state.get("peak_vram_mb", 0.0),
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
        batch_size=args.batch_size,
        shuffle=False,
        horizontal_flip=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logger = ExperimentLogger(out_dir, f"cvae_{args.image_size}", vars(args), args.wandb_project or None)

    start_epoch = 1
    best_val_loss = float("inf")
    total_train_seconds = 0.0
    fixed_val_imgs, fixed_val_masks, _ = next(iter(val_loader))
    fixed_val_imgs = fixed_val_imgs[:8]
    fixed_val_masks = fixed_val_masks[:8].to(device)
    fixed_z = torch.randn(8, args.latent_dim, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[cVAE] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        cur_beta = args.beta * min(1.0, epoch / max(args.kl_warmup_epochs, 1))
        tr_total = tr_recon = tr_kl = 0.0
        n_batches = 0

        for imgs, masks, _ in tqdm(train_loader, desc=f"cVAE Ep {epoch}/{args.epochs}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon, mu, logvar = model(imgs, masks)
                loss, r_loss, k_loss = vae_loss(recon, imgs, mu, logvar, beta=cur_beta)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_total += loss.item()
            tr_recon += r_loss.item()
            tr_kl += k_loss.item()
            n_batches += 1

        total_train_seconds += time.perf_counter() - t_ep

        model.eval()
        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                recon, mu, logvar = model(imgs, masks)
                loss, _, _ = vae_loss(recon, imgs, mu, logvar, beta=args.beta)
                val_total += loss.item()
                val_batches += 1

        val_loss = val_total / max(val_batches, 1)
        metrics = {
            "train/total_loss": tr_total / max(n_batches, 1),
            "train/recon_loss": tr_recon / max(n_batches, 1),
            "train/kl_loss": tr_kl / max(n_batches, 1),
            "val/total_loss": val_loss,
        }
        logger.log_scalars(metrics, step=epoch)
        print(
            f"Epoch {epoch:03d} | train={metrics['train/total_loss']:.1f} "
            f"(recon={metrics['train/recon_loss']:.1f}, kl={metrics['train/kl_loss']:.1f}) "
            f"| val={val_loss:.1f}"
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
            gen_v = model.sample(fixed_val_masks, z=fixed_z).cpu()
            m_rgb = onehot_to_rgb_tensor(fixed_val_masks)
            rows = []
            for k in range(8):
                rows.extend([m_rgb[k], fixed_val_imgs[k], gen_v[k]])
            save_image_grid(torch.stack(rows, dim=0), out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=3)

    logger.close()
    best_state = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_state["model"])
    evaluate_and_export(
        model,
        test_loader,
        out_dir,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=best_state.get("peak_vram_mb", peak_vram_mb),
        max_test_gen=args.max_test_gen,
    )


if __name__ == "__main__":
    main()
