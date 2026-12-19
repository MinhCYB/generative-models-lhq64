"""Unified evaluation pipeline for Stage 2 Conditional Semantic-to-Landscape models.

Computes:
  - FID & KID (mean ± std) via torch-fidelity
  - Semantic Alignment (mIoU & Pixel Accuracy) by re-segmenting generated images with SegFormer
  - Multi-modal Diversity (Cond-LPIPS) & Multi-seed Semantic Alignment (mIoU across 5 seeds per mask)
  - Merges sampling_stats.json (params, train time, VRAM, ms/img) into metrics.json
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from src.semantic import CLASS_NAMES, NUM_CLASSES, map_ade20k_to_8
from src.utils import get_device, save_json, seed_everything

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def list_images(folder: str | Path) -> List[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


@torch.no_grad()
def compute_semantic_alignment(
    gen_dir: Path,
    mask_dir: Path,
    device: torch.device,
    model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
    image_size: int = 256,
    max_samples: int = 1000,
    batch_size: int = 32,
) -> Tuple[float, float, Dict[str, float]]:
    """Measure mIoU and Pixel Accuracy by segmenting generated images with SegFormer."""
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    gen_paths = list_images(gen_dir)[:max_samples]
    inter = np.zeros(NUM_CLASSES, dtype=np.float64)
    union = np.zeros(NUM_CLASSES, dtype=np.float64)
    correct_pixels = 0
    total_pixels = 0

    for start in tqdm(range(0, len(gen_paths), batch_size), desc="SegFormer mIoU", leave=False):
        batch_paths = gen_paths[start : start + batch_size]
        pil_imgs = []
        gt_masks = []
        for gp in batch_paths:
            mp = mask_dir / f"{gp.stem}.png"
            if not mp.exists():
                continue
            with Image.open(gp) as im:
                pil_imgs.append(im.convert("RGB"))
            with Image.open(mp) as mk:
                mk = mk.convert("L")
                if mk.size != (image_size, image_size):
                    mk = mk.resize((image_size, image_size), Image.Resampling.NEAREST)
                gt_masks.append(np.array(mk, dtype=np.uint8))

        if not pil_imgs:
            continue

        inputs = processor(images=pil_imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(pixel_values=pixel_values).logits

        up = F.interpolate(logits.float(), size=(image_size, image_size), mode="bilinear", align_corners=False)
        preds = up.argmax(dim=1).cpu().numpy()

        for pred_ade, gt in zip(preds, gt_masks):
            pred = map_ade20k_to_8(pred_ade)
            correct_pixels += int((pred == gt).sum())
            total_pixels += gt.size
            for c in range(NUM_CLASSES):
                p_c = pred == c
                g_c = gt == c
                inter[c] += np.logical_and(p_c, g_c).sum()
                union[c] += np.logical_or(p_c, g_c).sum()

    per_class_iou: Dict[str, float] = {}
    valid_ious = []
    for c in range(NUM_CLASSES):
        if union[c] > 0:
            iou_c = float(inter[c] / union[c])
            per_class_iou[CLASS_NAMES[c]] = round(iou_c, 4)
            valid_ious.append(iou_c)
        else:
            per_class_iou[CLASS_NAMES[c]] = 0.0

    miou = float(np.mean(valid_ious)) if valid_ious else 0.0
    pixel_acc = float(correct_pixels / max(total_pixels, 1))
    return miou, pixel_acc, per_class_iou


@torch.no_grad()
def compute_multimodal_lpips(
    mm_dir: Path,
    device: torch.device,
    image_size: int = 256,
) -> float:
    """Compute average pairwise LPIPS across multiple seeds generated for the SAME mask."""
    import lpips

    if not mm_dir.exists():
        return 0.0

    # Group files like 000000_s0.png, 000000_s1.png ...
    groups: Dict[str, List[Path]] = {}
    for p in sorted(mm_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTENSIONS or "_s" not in p.stem:
            continue
        key = p.stem.rsplit("_s", 1)[0]
        groups.setdefault(key, []).append(p)

    if not groups:
        return 0.0

    loss_fn = lpips.LPIPS(net="alex").to(device).eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    all_dists = []
    for key, paths in tqdm(groups.items(), desc="Multi-modal Cond-LPIPS", leave=False):
        if len(paths) < 2:
            continue
        imgs = []
        for p in paths:
            with Image.open(p) as im:
                imgs.append(tfm(im.convert("RGB")))
        stack = torch.stack(imgs).to(device)  # (S, 3, H, W)
        pair_a, pair_b = [], []
        for i, j in combinations(range(len(paths)), 2):
            pair_a.append(stack[i])
            pair_b.append(stack[j])
        ta = torch.stack(pair_a)
        tb = torch.stack(pair_b)
        d = loss_fn(ta, tb).view(-1).cpu().numpy()
        all_dists.append(d)

    if not all_dists:
        return 0.0
    return float(np.concatenate(all_dists).mean())


@torch.no_grad()
def compute_multimodal_semantic_alignment(
    mm_dir: Path,
    mask_dir: Path,
    device: torch.device,
    model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
    image_size: int = 256,
    batch_size: int = 32,
) -> Dict[str, object]:
    """Measure mIoU and Pixel Accuracy across all random seeds in multimodal/ (e.g. 50 masks x 5 seeds)."""
    if not mm_dir.exists():
        return {}

    # Group files by seed suffix: e.g. 000000_s0.png -> seed "0", mask stem "000000"
    by_seed: Dict[str, List[Tuple[Path, Path]]] = {}
    mask_stems = set()
    for p in sorted(mm_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTENSIONS or "_s" not in p.stem:
            continue
        stem, seed_tag = p.stem.rsplit("_s", 1)
        mp = mask_dir / f"{stem}.png"
        if not mp.exists():
            continue
        by_seed.setdefault(seed_tag, []).append((p, mp))
        mask_stems.add(stem)

    if not by_seed:
        return {}

    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    per_seed = []
    for seed_tag in sorted(by_seed.keys(), key=lambda x: int(x) if x.isdigit() else x):
        pairs = by_seed[seed_tag]
        inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        union = np.zeros(NUM_CLASSES, dtype=np.float64)
        correct_pixels = 0
        total_pixels = 0

        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start : start + batch_size]
            pil_imgs = []
            gt_masks = []
            for gp, mp in batch_pairs:
                with Image.open(gp) as im:
                    pil_imgs.append(im.convert("RGB"))
                with Image.open(mp) as mk:
                    mk = mk.convert("L")
                    if mk.size != (image_size, image_size):
                        mk = mk.resize((image_size, image_size), Image.Resampling.NEAREST)
                    gt_masks.append(np.array(mk, dtype=np.uint8))

            inputs = processor(images=pil_imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(pixel_values=pixel_values).logits

            up = F.interpolate(
                logits.float(), size=(image_size, image_size), mode="bilinear", align_corners=False
            )
            preds = up.argmax(dim=1).cpu().numpy()

            for pred_ade, gt in zip(preds, gt_masks):
                pred = map_ade20k_to_8(pred_ade)
                correct_pixels += int((pred == gt).sum())
                total_pixels += gt.size
                for c in range(NUM_CLASSES):
                    p_c = pred == c
                    g_c = gt == c
                    inter[c] += np.logical_and(p_c, g_c).sum()
                    union[c] += np.logical_or(p_c, g_c).sum()

        valid_ious = [float(inter[c] / union[c]) for c in range(NUM_CLASSES) if union[c] > 0]
        miou_s = float(np.mean(valid_ious)) if valid_ious else 0.0
        acc_s = float(correct_pixels / max(total_pixels, 1))
        per_seed.append(
            {
                "seed_idx": int(seed_tag) if seed_tag.isdigit() else seed_tag,
                "num_masks": len(pairs),
                "miou": round(miou_s, 4),
                "pixel_acc": round(acc_s, 4),
            }
        )

    mious = [r["miou"] for r in per_seed]
    accs = [r["pixel_acc"] for r in per_seed]
    return {
        "num_masks": len(mask_stems),
        "num_seeds": len(per_seed),
        "miou_mean": round(float(np.mean(mious)), 4),
        "miou_std": round(float(np.std(mious)), 4),
        "pixel_acc_mean": round(float(np.mean(accs)), 4),
        "pixel_acc_std": round(float(np.std(accs)), 4),
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Conditional Semantic-to-Landscape models.")
    parser.add_argument("--real_dir", type=str, required=True, help="Path to test/ real images")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to test/ semantic masks")
    parser.add_argument("--gen_dir", type=str, required=True, help="Path to generated PNGs")
    parser.add_argument("--mm_dir", type=str, default="", help="Path to multimodal/ PNGs")
    parser.add_argument("--timing_json", type=str, default="")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_seg_eval", type=int, default=1000)
    parser.add_argument(
        "--mm_only",
        action="store_true",
        help="Only compute multi-seed semantic alignment (mIoU/Acc on mm_dir) and merge into existing metrics.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    if args.mm_only:
        if not args.mm_dir:
            raise ValueError("--mm_dir is required when --mm_only is set.")
        results: Dict[str, object] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        )
        mm_align = compute_multimodal_semantic_alignment(
            Path(args.mm_dir), Path(args.mask_dir), device=device, image_size=args.image_size
        )
        if mm_align:
            results["multimodal_alignment"] = mm_align
            print(
                f"[CondEval] Multi-seed mIoU ({mm_align['num_masks']} masks x {mm_align['num_seeds']} seeds): "
                f"{mm_align['miou_mean']:.4f} ± {mm_align['miou_std']:.4f} | "
                f"Pixel Acc: {mm_align['pixel_acc_mean']:.4f} ± {mm_align['pixel_acc_std']:.4f}"
            )
        save_json(results, metrics_path)
        return

    real_paths = list_images(args.real_dir)
    gen_paths = list_images(args.gen_dir)
    print(f"[CondEval] Real: {len(real_paths)} | Gen: {len(gen_paths)} | Device: {device}")

    results = {
        "real_dir": str(args.real_dir),
        "gen_dir": str(args.gen_dir),
        "num_real": len(real_paths),
        "num_gen": len(gen_paths),
    }

    # 1. FID & KID
    from torch_fidelity import calculate_metrics

    kid_subset = min(1000, len(real_paths), len(gen_paths))
    tf_metrics = calculate_metrics(
        input1=str(args.gen_dir),
        input2=str(args.real_dir),
        cuda=(device.type == "cuda"),
        isc=False,
        fid=True,
        kid=True,
        kid_subset_size=kid_subset,
        verbose=False,
    )
    results["fid"] = round(float(tf_metrics["frechet_inception_distance"]), 4)
    results["kid_mean"] = round(float(tf_metrics["kernel_inception_distance_mean"]), 6)
    results["kid_std"] = round(float(tf_metrics["kernel_inception_distance_std"]), 6)
    print(f"[CondEval] FID: {results['fid']:.4f} | KID: {results['kid_mean']:.6f} ± {results['kid_std']:.6f}")

    # 2. Semantic Alignment (mIoU & Pixel Acc)
    miou, pixel_acc, per_class = compute_semantic_alignment(
        Path(args.gen_dir),
        Path(args.mask_dir),
        device=device,
        image_size=args.image_size,
        max_samples=args.max_seg_eval,
    )
    results["miou"] = round(miou, 4)
    results["pixel_acc"] = round(pixel_acc, 4)
    results["per_class_iou"] = per_class
    print(f"[CondEval] mIoU: {miou:.4f} | Pixel Acc: {pixel_acc:.4f}")

    # 3. Multi-modal Diversity (Cond-LPIPS) & Multi-seed Semantic Alignment (mIoU across seeds)
    if args.mm_dir:
        cond_lpips = compute_multimodal_lpips(Path(args.mm_dir), device=device, image_size=args.image_size)
        results["cond_lpips"] = round(cond_lpips, 4)
        print(f"[CondEval] Multi-modal Cond-LPIPS: {cond_lpips:.4f}")

        mm_align = compute_multimodal_semantic_alignment(
            Path(args.mm_dir), Path(args.mask_dir), device=device, image_size=args.image_size
        )
        if mm_align:
            results["multimodal_alignment"] = mm_align
            print(
                f"[CondEval] Multi-seed mIoU ({mm_align['num_masks']} masks x {mm_align['num_seeds']} seeds): "
                f"{mm_align['miou_mean']:.4f} ± {mm_align['miou_std']:.4f} | "
                f"Pixel Acc: {mm_align['pixel_acc_mean']:.4f} ± {mm_align['pixel_acc_std']:.4f}"
            )

    # 4. Merge timing stats
    if args.timing_json and Path(args.timing_json).exists():
        with Path(args.timing_json).open("r", encoding="utf-8") as f:
            results["efficiency"] = json.load(f)

    save_json(results, out_dir / "metrics.json")
    print(f"[CondEval] Saved metrics to {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
