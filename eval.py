"""Unified evaluation pipeline for all generative models on LHQ (64/128/256).

Computes:
  - FID & KID (mean ± std) via torch-fidelity
  - Improved Precision & Recall (Kynkaanniemi et al., 2019) on Inception-v3 features
  - Intra-set LPIPS diversity (generated vs real reference)
  - Uncurated 8x8 sample grid
  - Nearest-Neighbor memorization check (Gen->Train vs Test->Train baseline) on Inception-v3 features
  - Merges sampling_stats.json (params, train time, VRAM, ms/img, imgs/sec) into metrics.json
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from src.utils import get_device, save_image_grid, save_json, seed_everything

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class ImagePathDataset(Dataset):
    """Loads images from a list of file paths with a given transform."""

    def __init__(self, paths: List[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def list_images(folder: str | Path) -> List[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise RuntimeError(f"No images found in {root}")
    return paths


@torch.no_grad()
def extract_inception_features(
    paths: List[Path],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> np.ndarray:
    """Extract 2048-D Inception-v3 pool features for Precision/Recall and NN check."""
    weights = models.Inception_V3_Weights.DEFAULT
    net = models.inception_v3(weights=weights)
    net.fc = nn.Identity()
    net.eval().to(device)

    tfm = transforms.Compose(
        [
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    loader = DataLoader(
        ImagePathDataset(paths, tfm),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    feats = []
    for batch in tqdm(loader, desc="Extracting Inception features", leave=False):
        out = net(batch.to(device, non_blocking=True))
        if isinstance(out, tuple):
            out = out[0]
        feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _pairwise_radii(features: np.ndarray, k: int = 3, chunk_size: int = 512) -> np.ndarray:
    """Compute k-th nearest neighbor Euclidean distance within a feature set."""
    x = torch.from_numpy(features).float()
    n = x.size(0)
    radii = torch.empty(n, dtype=torch.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dists = torch.cdist(x[start:end], x, p=2)
        # k+1 because distance to self is 0
        knn = torch.topk(dists, k=min(k + 1, n), largest=False).values
        radii[start:end] = knn[:, -1]
    return radii.numpy()


def compute_improved_precision_recall(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    k: int = 3,
    chunk_size: int = 512,
) -> Tuple[float, float]:
    """Improved Precision & Recall (Kynkaanniemi et al., NeurIPS 2019)."""
    real_radii = torch.from_numpy(_pairwise_radii(real_feats, k=k, chunk_size=chunk_size))
    gen_radii = torch.from_numpy(_pairwise_radii(gen_feats, k=k, chunk_size=chunk_size))

    real_t = torch.from_numpy(real_feats).float()
    gen_t = torch.from_numpy(gen_feats).float()

    # Precision: fraction of generated samples inside at least one real k-NN sphere
    prec_hits = 0
    for start in range(0, gen_t.size(0), chunk_size):
        end = min(start + chunk_size, gen_t.size(0))
        dists = torch.cdist(gen_t[start:end], real_t, p=2)
        in_manifold = (dists <= real_radii.unsqueeze(0)).any(dim=1)
        prec_hits += int(in_manifold.sum().item())
    precision = prec_hits / max(gen_t.size(0), 1)

    # Recall: fraction of real samples inside at least one generated k-NN sphere
    rec_hits = 0
    for start in range(0, real_t.size(0), chunk_size):
        end = min(start + chunk_size, real_t.size(0))
        dists = torch.cdist(real_t[start:end], gen_t, p=2)
        in_manifold = (dists <= gen_radii.unsqueeze(0)).any(dim=1)
        rec_hits += int(in_manifold.sum().item())
    recall = rec_hits / max(real_t.size(0), 1)

    return float(precision), float(recall)


@torch.no_grad()
def compute_intra_lpips(
    paths: List[Path],
    device: torch.device,
    image_size: int = 128,
    num_pairs: int = 1000,
    batch_size: int = 64,
    seed: int = 42,
) -> float:
    """Measure perceptual diversity as average LPIPS between random image pairs."""
    import lpips

    loss_fn = lpips.LPIPS(net="alex").to(device).eval()
    rng = random.Random(seed)
    n = len(paths)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(num_pairs)]

    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    scores = []
    for start in tqdm(range(0, num_pairs, batch_size), desc="Computing Intra-LPIPS", leave=False):
        batch_pairs = pairs[start : start + batch_size]
        imgs_a = []
        imgs_b = []
        for i, j in batch_pairs:
            with Image.open(paths[i]) as ia, Image.open(paths[j]) as ib:
                imgs_a.append(tfm(ia.convert("RGB")))
                imgs_b.append(tfm(ib.convert("RGB")))
        ta = torch.stack(imgs_a).to(device)
        tb = torch.stack(imgs_b).to(device)
        dist = loss_fn(ta, tb).view(-1).cpu().numpy()
        scores.append(dist)
    return float(np.concatenate(scores).mean())


def save_uncurated_grid(paths: List[Path], out_path: Path, image_size: int = 128, seed: int = 42) -> None:
    """Save an uncurated 8x8 grid of randomly selected images."""
    rng = random.Random(seed)
    chosen = rng.sample(paths, min(64, len(paths)))
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    tensors = []
    for p in chosen:
        with Image.open(p) as img:
            tensors.append(tfm(img.convert("RGB")))
    save_image_grid(torch.stack(tensors), out_path, nrow=8)


def _max_cosine_nn(
    query_feats: np.ndarray,
    ref_feats: np.ndarray,
    chunk_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max cosine similarity and argmax index for each query against ref_feats."""
    q_norm = F.normalize(torch.from_numpy(query_feats).float(), dim=1)
    r_norm = F.normalize(torch.from_numpy(ref_feats).float(), dim=1)
    best_sims = []
    best_idxs = []
    for start in range(0, q_norm.size(0), chunk_size):
        sims = q_norm[start : start + chunk_size] @ r_norm.T
        vals, idx = sims.max(dim=1)
        best_sims.append(vals.numpy())
        best_idxs.append(idx.numpy())
    return np.concatenate(best_sims, axis=0), np.concatenate(best_idxs, axis=0)


def _summarize_sims(sims: np.ndarray) -> Dict[str, float]:
    return {
        "mean": round(float(np.mean(sims)), 4),
        "std": round(float(np.std(sims)), 4),
        "median": round(float(np.median(sims)), 4),
        "p95": round(float(np.percentile(sims, 95)), 4),
        "max": round(float(np.max(sims)), 4),
    }


def _save_nn_histogram(
    gen_sims: np.ndarray,
    test_sims: np.ndarray | None,
    out_path: Path,
) -> None:
    """Save histogram comparing Gen->Train vs Test->Train nearest-neighbor cosine similarity."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=150)
    bins = np.linspace(0.5, 1.0, 41)
    ax.hist(
        gen_sims,
        bins=bins,
        alpha=0.65,
        density=True,
        label=f"Gen → Train (mean={gen_sims.mean():.3f}, p95={np.percentile(gen_sims, 95):.3f})",
    )
    if test_sims is not None and len(test_sims) > 0:
        ax.hist(
            test_sims,
            bins=bins,
            alpha=0.55,
            density=True,
            label=f"Test → Train (mean={test_sims.mean():.3f}, p95={np.percentile(test_sims, 95):.3f})",
        )
    ax.set_xlabel("Max Cosine Similarity (Inception-v3 2048-D)")
    ax.set_ylabel("Density")
    ax.set_title("Nearest-Neighbor Similarity Distribution vs. Training Set")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_nearest_neighbor_check(
    gen_paths: List[Path],
    gen_feats: np.ndarray,
    train_dir: str | Path,
    out_path: Path,
    device: torch.device,
    real_feats: np.ndarray | None = None,
    image_size: int = 256,
    num_queries: int = 1000,
    num_visual_pairs: int = 8,
    max_train_ref: int = 0,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, object]:
    """Find nearest training-set neighbors (Inception-v3 cosine similarity) + Test->Train baseline."""
    train_paths = list_images(train_dir)
    rng = random.Random(seed)
    if max_train_ref > 0 and len(train_paths) > max_train_ref:
        train_paths = rng.sample(train_paths, max_train_ref)

    train_feats = extract_inception_features(train_paths, device=device, batch_size=batch_size)

    n_q = min(num_queries, len(gen_paths))
    q_indices = rng.sample(range(len(gen_paths)), n_q)
    gen_sims, gen_best_idx = _max_cosine_nn(gen_feats[q_indices], train_feats)

    test_sims = None
    if real_feats is not None and len(real_feats) > 0:
        n_rq = min(num_queries, len(real_feats))
        rq_indices = rng.sample(range(len(real_feats)), n_rq)
        test_sims, _ = _max_cosine_nn(real_feats[rq_indices], train_feats)

    # Visual 8x2 grid using first num_visual_pairs queries
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    vis_n = min(num_visual_pairs, n_q)
    top_row, bot_row = [], []
    for qi, ti in zip(q_indices[:vis_n], gen_best_idx[:vis_n].tolist()):
        with Image.open(gen_paths[qi]) as g_img, Image.open(train_paths[ti]) as t_img:
            top_row.append(tfm(g_img.convert("RGB")))
            bot_row.append(tfm(t_img.convert("RGB")))

    grid_tensors = torch.stack(top_row + bot_row)
    save_image_grid(grid_tensors, out_path, nrow=len(top_row))

    hist_path = out_path.parent / "nn_similarity_hist.png"
    _save_nn_histogram(gen_sims, test_sims, hist_path)

    stats: Dict[str, object] = {
        "feature_space": "inception_v3_pool3_2048d",
        "num_queries": n_q,
        "num_train_ref": len(train_paths),
        "gen_to_train": _summarize_sims(gen_sims),
    }
    if test_sims is not None:
        stats["test_to_train"] = _summarize_sims(test_sims)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified evaluation script for LHQ (64/128/256) models.")
    parser.add_argument("--real_dir", type=str, required=True, help="Path to test/ real images")
    parser.add_argument("--gen_dir", type=str, required=True, help="Path to generated PNGs")
    parser.add_argument("--train_dir", type=str, default="", help="Optional train/ dir for NN check")
    parser.add_argument("--timing_json", type=str, default="", help="Optional sampling_stats.json")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for metrics & plots")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--lpips_pairs", type=int, default=1000)
    parser.add_argument("--nn_queries", type=int, default=1000, help="Number of query images for NN memorization check")
    parser.add_argument(
        "--nn_max_train",
        type=int,
        default=0,
        help="Max training images for NN check (0 = use all training images)",
    )
    parser.add_argument(
        "--nn_only",
        action="store_true",
        help="Only run the Nearest-Neighbor memorization check and merge into existing metrics.json",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_real_lpips", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_paths = list_images(args.real_dir)
    gen_paths = list_images(args.gen_dir)
    print(f"[Eval] Real images: {len(real_paths)} | Generated images: {len(gen_paths)} | Device: {device}")

    metrics_path = out_dir / "metrics.json"
    if args.nn_only:
        if not args.train_dir:
            raise ValueError("--train_dir is required when --nn_only is set.")
        results: Dict[str, object] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        )
        real_feats = extract_inception_features(real_paths, device=device, batch_size=args.batch_size)
        gen_feats = extract_inception_features(gen_paths, device=device, batch_size=args.batch_size)
        nn_stats = run_nearest_neighbor_check(
            gen_paths,
            gen_feats,
            train_dir=args.train_dir,
            out_path=out_dir / "nearest_neighbors_8x2.png",
            device=device,
            real_feats=real_feats,
            image_size=args.image_size,
            num_queries=args.nn_queries,
            max_train_ref=args.nn_max_train,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["mean_nn_cosine_sim"] = nn_stats["gen_to_train"]["mean"]
        results["nn_memorization"] = nn_stats
        save_json(results, metrics_path)
        print(f"[Eval] NN Memorization (Gen->Train): {nn_stats['gen_to_train']}")
        if "test_to_train" in nn_stats:
            print(f"[Eval] NN Baseline (Test->Train):   {nn_stats['test_to_train']}")
        return

    results = {
        "real_dir": str(args.real_dir),
        "gen_dir": str(args.gen_dir),
        "num_real": len(real_paths),
        "num_gen": len(gen_paths),
    }

    # 1. FID & KID via torch-fidelity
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
    print(f"[Eval] FID: {results['fid']:.4f} | KID: {results['kid_mean']:.6f} ± {results['kid_std']:.6f}")

    # 2. Improved Precision & Recall (on Inception-v3 features)
    real_feats = extract_inception_features(real_paths, device=device, batch_size=args.batch_size)
    gen_feats = extract_inception_features(gen_paths, device=device, batch_size=args.batch_size)
    precision, recall = compute_improved_precision_recall(real_feats, gen_feats, k=3)
    results["precision"] = round(precision, 4)
    results["recall"] = round(recall, 4)
    print(f"[Eval] Precision: {precision:.4f} | Recall: {recall:.4f}")

    # 3. Intra-set LPIPS diversity
    gen_lpips = compute_intra_lpips(
        gen_paths,
        device=device,
        image_size=args.image_size,
        num_pairs=args.lpips_pairs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    results["intra_lpips_gen"] = round(gen_lpips, 4)
    if not args.skip_real_lpips:
        real_lpips = compute_intra_lpips(
            real_paths,
            device=device,
            image_size=args.image_size,
            num_pairs=args.lpips_pairs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["intra_lpips_real"] = round(real_lpips, 4)
    print(f"[Eval] Intra-LPIPS (Gen): {gen_lpips:.4f}")

    # 4. Uncurated 8x8 grid
    save_uncurated_grid(gen_paths, out_dir / "uncurated_8x8.png", image_size=args.image_size, seed=args.seed)

    # 5. Nearest-Neighbor Memorization Check
    if args.train_dir:
        nn_stats = run_nearest_neighbor_check(
            gen_paths,
            gen_feats,
            train_dir=args.train_dir,
            out_path=out_dir / "nearest_neighbors_8x2.png",
            device=device,
            real_feats=real_feats,
            image_size=args.image_size,
            num_queries=args.nn_queries,
            max_train_ref=args.nn_max_train,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["mean_nn_cosine_sim"] = nn_stats["gen_to_train"]["mean"]
        results["nn_memorization"] = nn_stats
        print(f"[Eval] NN Memorization (Gen->Train): {nn_stats['gen_to_train']}")
        if "test_to_train" in nn_stats:
            print(f"[Eval] NN Baseline (Test->Train):   {nn_stats['test_to_train']}")

    # 6. Merge sampling_stats.json if provided
    if args.timing_json and Path(args.timing_json).exists():
        with Path(args.timing_json).open("r", encoding="utf-8") as f:
            results["efficiency"] = json.load(f)

    save_json(results, out_dir / "metrics.json")
    print(f"[Eval] All metrics saved to {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
