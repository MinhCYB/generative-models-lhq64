"""Extract 8-class pseudo semantic masks for LHQ splits using pretrained SegFormer-ADE20K.

Uses `nvidia/segformer-b2-finetuned-ade-512-512` once to generate grayscale PNG masks
(pixel values 0..7) matching every image in `train/`, `val/`, and `test/`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.semantic import CLASS_NAMES, map_ade20k_to_8, mask_id_to_rgb
from src.utils import get_device

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def list_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


@torch.no_grad()
def extract_split(
    img_dir: Path,
    mask_dir: Path,
    processor,
    model,
    device: torch.device,
    batch_size: int = 32,
    image_size: int = 256,
    use_amp: bool = True,
) -> int:
    mask_dir.mkdir(parents=True, exist_ok=True)
    paths = list_images(img_dir)
    processed = 0

    for start in tqdm(range(0, len(paths), batch_size), desc=f"Masks {img_dir.name}"):
        batch_paths = paths[start : start + batch_size]
        pil_imgs = []
        out_paths = []
        for p in batch_paths:
            op = mask_dir / f"{p.stem}.png"
            if op.exists():
                processed += 1
                continue
            with Image.open(p) as im:
                pil_imgs.append(im.convert("RGB"))
            out_paths.append(op)

        if not pil_imgs:
            continue

        inputs = processor(images=pil_imgs, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits  # (B, 150, h, w)

        upsampled = F.interpolate(
            logits.float(),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )
        preds = upsampled.argmax(dim=1).cpu().numpy()  # (B, H, W) in 0..149

        for pred, op in zip(preds, out_paths):
            m8 = map_ade20k_to_8(pred)
            Image.fromarray(m8, mode="L").save(op, format="PNG")
            processed += 1

    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 8-class semantic masks via SegFormer-ADE20K.")
    parser.add_argument("--data_dir", type=str, default="data/lhq256_15k")
    parser.add_argument("--mask_dir", type=str, default="data/lhq256_15k_masks")
    parser.add_argument("--model_id", type=str, default="nvidia/segformer-b2-finetuned-ade-512-512")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    device = get_device()
    print(f"[Masks] Loading {args.model_id} on {device}...")
    processor = AutoImageProcessor.from_pretrained(args.model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(args.model_id).to(device).eval()

    data_root = Path(args.data_dir)
    mask_root = Path(args.mask_dir)
    mask_root.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split in ("train", "val", "test"):
        split_img_dir = data_root / split
        if not split_img_dir.exists():
            continue
        counts[split] = extract_split(
            split_img_dir,
            mask_root / split,
            processor,
            model,
            device=device,
            batch_size=args.batch_size,
            image_size=args.image_size,
            use_amp=args.amp,
        )

    # Save a quick 4-pair visual sanity preview (image | colorized mask)
    val_imgs = list_images(data_root / "val")[:4]
    if val_imgs:
        rows = []
        for p in val_imgs:
            im = np.array(Image.open(p).convert("RGB").resize((args.image_size, args.image_size)))
            mk = np.array(Image.open(mask_root / "val" / f"{p.stem}.png"))
            mk_rgb = mask_id_to_rgb(mk)
            rows.append(np.concatenate([im, mk_rgb], axis=1))
        preview = np.concatenate(rows, axis=0)
        Image.fromarray(preview).save(mask_root / "preview_pairs.png")

    meta = {
        "model_id": args.model_id,
        "image_size": args.image_size,
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "counts": counts,
    }
    with (mask_root / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Masks] Done! Saved masks to {mask_root}: {counts}")


if __name__ == "__main__":
    main()
