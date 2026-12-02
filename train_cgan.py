"""Training & conditional sampling script for cGAN (Pix2Pix U-Net + PatchGAN) on LHQ 256x256."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.data_cond import create_cond_dataloader
from src.models import ConditionalUNetGenerator, PatchGANDiscriminator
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
    gen: ConditionalUNetGenerator,
    disc_params: int,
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
    gen.eval()
    seed_everything(seed)

    gen_dir = out_dir / "generated"
    mm_dir = out_dir / "multimodal"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mm_dir.mkdir(parents=True, exist_ok=True)

    sample_batch = next(iter(test_loader))
    _ = gen.sample(sample_batch[1][: min(8, sample_batch[1].size(0))].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    saved = 0
    comp_rows = []
    mm_masks_saved = 0
    mm_grid_rows = []

    for real_imgs, mask_oh, _ in tqdm(test_loader, desc="[cGAN] Generating test samples"):
        if saved >= max_test_gen:
            break
        b = min(mask_oh.size(0), max_test_gen - saved)
        real_imgs = real_imgs[:b]
        mask_oh = mask_oh[:b].to(device, non_blocking=True)

        gen_imgs = gen.sample(mask_oh)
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
                g_s = gen.sample(m_sub)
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

    gen_params = count_parameters(gen, trainable_only=False)
    stats = {
        "model": "ConditionalGAN (Pix2Pix-UNet + PatchGAN)",
        "image_size": gen.image_size,
        "params": gen_params + disc_params,
        "generator_params": gen_params,
        "discriminator_params": disc_params,
        "num_gen": saved,
        "train_seconds": round(train_seconds, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gen_seconds": round(gen_seconds, 4),
        "ms_per_image": round((gen_seconds / max(saved, 1)) * 1000.0, 4),
        "images_per_sec": round(saved / max(gen_seconds, 1e-8), 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    save_json(stats, out_dir / "sampling_stats.json")
    print(f"[cGAN] Generation stats: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cGAN (Pix2Pix U-Net + PatchGAN) on LHQ.")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--mask_dir", type=str, default="data/lhq256_15k_masks")
    parser.add_argument("--out_dir", type=str, default="outputs_cond/cgan")
    parser.add_argument("--image_size", type=int, default=256, choices=[128, 256])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr_g", type=float, default=1e-4)
    parser.add_argument("--lr_d", type=float, default=4e-4)
    parser.add_argument("--lambda_l1", type=float, default=15.0, help="L1 pixel alignment weight")
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--base_channels", type=int, default=64)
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

    gen = ConditionalUNetGenerator(
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        image_size=args.image_size,
    ).to(device)
    disc = PatchGANDiscriminator(
        in_channels=3,
        base_channels=args.base_channels,
        use_spectral_norm=True,
    ).to(device)

    disc_params = count_parameters(disc)
    print(
        f"[cGAN] G params: {count_parameters(gen):,} | D params: {disc_params:,} "
        f"| Image: {args.image_size}x{args.image_size} | Device: {device}"
    )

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
        ckpt_path = args.checkpoint or str(ckpt_dir / "latest.pt")
        state = torch.load(ckpt_path, map_location=device)
        gen.load_state_dict(state["gen"])
        evaluate_and_export(
            gen,
            disc_params,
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

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr_g, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.0, 0.9))
    use_amp = args.amp and device.type == "cuda"
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    logger = ExperimentLogger(out_dir, f"cgan_{args.image_size}", vars(args), args.wandb_project or None)

    start_epoch = 1
    total_train_seconds = 0.0
    fixed_val_imgs, fixed_val_masks, _ = next(iter(val_loader))
    fixed_val_imgs = fixed_val_imgs[:8]
    fixed_val_masks = fixed_val_masks[:8].to(device)
    fixed_z = torch.randn(8, args.latent_dim, device=device)
    fixed_noise_map = torch.randn(8, 1, args.image_size, args.image_size, device=device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        gen.load_state_dict(ckpt["gen"])
        disc.load_state_dict(ckpt["disc"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        start_epoch = ckpt["epoch"] + 1
        total_train_seconds = ckpt.get("train_seconds", 0.0)
        print(f"[cGAN] Resumed from {args.resume} at epoch {start_epoch}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    peak_vram_mb = 0.0
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        gen.train()
        disc.train()
        sum_d = sum_g_adv = sum_l1 = 0.0
        n_batches = 0

        for real_imgs, masks, _ in tqdm(train_loader, desc=f"cGAN Ep {epoch}/{args.epochs}", leave=False):
            real_imgs = real_imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # 1) Update PatchGAN Discriminator (Hinge Loss)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                fake_imgs = gen(masks)
                logits_real = disc(real_imgs, masks)
                logits_fake = disc(fake_imgs.detach(), masks)
                loss_d = F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean()

            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # 2) Update Generator (Hinge Adv + L1 alignment)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_fake_g = disc(fake_imgs, masks)
                loss_adv = -logits_fake_g.mean()
                loss_l1 = F.l1_loss(fake_imgs, real_imgs)
                loss_g = loss_adv + args.lambda_l1 * loss_l1

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            sum_d += loss_d.item()
            sum_g_adv += loss_adv.item()
            sum_l1 += loss_l1.item()
            n_batches += 1

        total_train_seconds += time.perf_counter() - t_ep
        metrics = {
            "train/loss_d": sum_d / max(n_batches, 1),
            "train/loss_g_adv": sum_g_adv / max(n_batches, 1),
            "train/loss_l1": sum_l1 / max(n_batches, 1),
        }
        logger.log_scalars(metrics, step=epoch)
        print(
            f"Epoch {epoch:03d} | loss_D={metrics['train/loss_d']:.3f} "
            f"| loss_G_adv={metrics['train/loss_g_adv']:.3f} | L1={metrics['train/loss_l1']:.4f}"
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
            gen_v = gen.sample(fixed_val_masks, z=fixed_z, noise_map=fixed_noise_map).cpu()
            m_rgb = onehot_to_rgb_tensor(fixed_val_masks)
            rows = []
            for k in range(8):
                rows.extend([m_rgb[k], fixed_val_imgs[k], gen_v[k]])
            save_image_grid(torch.stack(rows, dim=0), out_dir / "progress" / f"epoch_{epoch:03d}.png", nrow=3)

    logger.close()
    evaluate_and_export(
        gen,
        disc_params,
        test_loader,
        out_dir,
        device,
        args.seed,
        train_seconds=total_train_seconds,
        peak_vram_mb=peak_vram_mb,
        max_test_gen=args.max_test_gen,
    )


if __name__ == "__main__":
    main()
