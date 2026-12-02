"""Generate Reference Upper-Bound samples from a pretrained LHQ-256 Diffusers model.

Outputs 64x64 lossless PNGs and timing stats so `eval.py` can score the external
pretrained baseline on the exact same `test/` split and resolution as our models.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from tqdm import tqdm

from src.utils import get_device, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pretrained LHQ reference samples.")
    parser.add_argument("--model_id", type=str, default="crab27/ddpm-landscape")
    parser.add_argument("--out_dir", type=str, default="outputs/ref_pretrained_lhq")
    parser.add_argument("--num_gen", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from diffusers import DDIMPipeline, DDIMScheduler

    seed_everything(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    gen_dir = out_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = DDIMPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    saved = 0
    t0 = time.perf_counter()
    pbar = tqdm(total=args.num_gen, desc=f"Ref {args.model_id} (256->{args.image_size})")

    while saved < args.num_gen:
        cur_b = min(args.batch_size, args.num_gen - saved)
        with torch.no_grad():
            images = pipe(
                batch_size=cur_b,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).images
        for img in images:
            resized = img.convert("RGB").resize(
                (args.image_size, args.image_size), Image.Resampling.LANCZOS
            )
            resized.save(gen_dir / f"{saved:06d}.png", format="PNG")
            saved += 1
        pbar.update(cur_b)
    pbar.close()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_seconds = time.perf_counter() - t0

    stats = {
        "model": f"Reference Pretrained ({args.model_id}, 256->{args.image_size})",
        "num_gen": args.num_gen,
        "num_inference_steps": args.num_inference_steps,
        "gen_seconds": round(gen_seconds, 4),
        "ms_per_image": round((gen_seconds / max(args.num_gen, 1)) * 1000.0, 4),
        "images_per_sec": round(args.num_gen / max(gen_seconds, 1e-8), 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    save_json(stats, out_dir / "sampling_stats.json")
    print(f"[Reference] Done! Stats: {stats}")


if __name__ == "__main__":
    main()
