"""Prepare standardized 64x64 LHQ landscape dataset (train/val/test PNG splits).

Supports:
  1. Streaming directly from Hugging Face (`yaboidimsum/LHQ256`) without downloading 155 GB.
  2. Sampling from a local directory (e.g., Kaggle mounted `/kaggle/input/...`).
"""

import argparse
import json
import random
from pathlib import Path
from typing import Iterator, Tuple

from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def center_crop_and_resize(img: Image.Image, image_size: int) -> Image.Image:
    """Center-crop to square and resize using high-quality Lanczos resampling."""
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if side != image_size:
        img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
    return img


def iter_hf_images(dataset_name: str, total_needed: int, seed: int) -> Iterator[Image.Image]:
    """Stream landscape images from Hugging Face Datasets."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=500)

    count = 0
    for sample in ds:
        if count >= total_needed:
            break
        img = sample.get("image") or sample.get("img")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            continue
        yield img
        count += 1


def iter_local_images(local_dir: str, total_needed: int, seed: int) -> Iterator[Image.Image]:
    """Sample images from a local directory (e.g., mounted Kaggle input)."""
    root = Path(local_dir)
    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(paths) < total_needed:
        raise RuntimeError(
            f"Found only {len(paths)} images in {local_dir}, need {total_needed}."
        )
    rng = random.Random(seed)
    rng.shuffle(paths)
    for p in paths[:total_needed]:
        try:
            with Image.open(p) as img:
                yield img.copy()
        except Exception:
            continue


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized 64x64 LHQ dataset.")
    parser.add_argument("--source", choices=["hf", "local"], default="hf")
    parser.add_argument("--hf_dataset", type=str, default="larrygzlb1994/lhq_256")
    parser.add_argument("--local_dir", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="data/lhq128_15k")
    parser.add_argument("--num_train", type=int, default=10000)
    parser.add_argument("--num_val", type=int, default=1000)
    parser.add_argument("--num_test", type=int, default=4000)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total = args.num_train + args.num_val + args.num_test
    out_root = Path(args.out_dir)
    splits: Tuple[Tuple[str, int], ...] = (
        ("train", args.num_train),
        ("val", args.num_val),
        ("test", args.num_test),
    )
    for split_name, _ in splits:
        (out_root / split_name).mkdir(parents=True, exist_ok=True)

    if args.source == "hf":
        image_iter = iter_hf_images(args.hf_dataset, total, args.seed)
    else:
        if not args.local_dir:
            raise ValueError("--local_dir is required when --source local")
        image_iter = iter_local_images(args.local_dir, total, args.seed)

    # Assign deterministic split indices
    split_labels = (
        ["train"] * args.num_train + ["val"] * args.num_val + ["test"] * args.num_test
    )
    rng = random.Random(args.seed)
    rng.shuffle(split_labels)

    counters = {"train": 0, "val": 0, "test": 0}
    pbar = tqdm(total=total, desc=f"Preparing LHQ {args.image_size}x{args.image_size}")

    for idx, img in enumerate(image_iter):
        if idx >= total:
            break
        split_name = split_labels[idx]
        processed = center_crop_and_resize(img, args.image_size)
        out_path = out_root / split_name / f"{counters[split_name]:06d}.png"
        processed.save(out_path, format="PNG")
        counters[split_name] += 1
        pbar.update(1)

    pbar.close()

    meta = {
        "source": args.source,
        "hf_dataset": args.hf_dataset if args.source == "hf" else None,
        "local_dir": args.local_dir if args.source == "local" else None,
        "image_size": args.image_size,
        "seed": args.seed,
        "counts": counters,
    }
    with (out_root / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done! Saved dataset to {out_root}: {counters}")


if __name__ == "__main__":
    main()
