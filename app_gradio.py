"""Interactive 2-Tab Gradio Demo for Topic 4 (Stage 2 Semantic-to-Landscape & Stage 1 Unconditional).

Usage (e.g. on Colab):
  python app_gradio.py \
      --stage1_dir /content/drive/MyDrive/DL_Topic4_LHQ256/outputs \
      --stage2_dir /content/drive/MyDrive/DL_Topic4_LHQ256/outputs_cond \
      --share
"""

import argparse
import base64
import io
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.models import (
    CompactUNet,
    ConditionalConvVAE,
    ConditionalUNetGenerator,
    ConvVAE,
    DCGANGenerator,
    GaussianDiffusion,
    build_conditional_ddpm,
)
from src.semantic import (
    CLASS_NAMES_VI,
    NUM_CLASSES,
    PALETTE_HEX,
    build_preset_masks,
    mask_id_to_onehot,
    mask_id_to_rgb,
    rgb_to_mask_id,
)
from src.utils import get_device, seed_everything, slerp, tensor_to_uint8_images


def _render_strip_html(
    rows: List[Tuple[str, str, Optional[List[Image.Image]], List[float]]],
) -> str:
    """Render per-model SLERP interpolation strips (Seed A -> intermediate -> Seed B)."""
    blocks = []
    for title, timing_label, imgs, alphas in rows:
        n = len(alphas)
        if imgs is not None:
            cells = []
            for idx, (im, a) in enumerate(zip(imgs, alphas)):
                if idx == 0:
                    tag = "Seed A (α=0.00)"
                    border = "2px solid #2563eb"
                elif idx == n - 1:
                    tag = "Seed B (α=1.00)"
                    border = "2px solid #16a34a"
                else:
                    tag = f"α = {a:.2f}"
                    border = "1px solid #cbd5e1"
                cells.append(
                    f'<div style="text-align:center;">'
                    f'<img src="{_pil_to_b64(im)}" '
                    f'style="width:100%;aspect-ratio:1/1;object-fit:contain;border-radius:8px;'
                    f'border:{border};display:block;" />'
                    f'<div style="font-size:11px;color:#334155;margin-top:4px;font-weight:600;">{tag}</div>'
                    f"</div>"
                )
            grid = (
                f'<div style="display:grid;grid-template-columns:repeat({n},minmax(0,1fr));gap:10px;">'
                + "".join(cells)
                + "</div>"
            )
        else:
            grid = (
                '<div style="padding:20px;text-align:center;background:#f1f5f9;color:#64748b;'
                'border-radius:8px;font-size:13px;">Chưa có checkpoint</div>'
            )
        blocks.append(
            f'<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;'
            f'padding:12px;margin-bottom:12px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-weight:700;font-size:14px;color:#0f172a;">{title}</span>'
            f'<span style="font-size:12px;color:#475569;">{timing_label}</span>'
            f"</div>{grid}</div>"
        )
    return "".join(blocks)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = tensor_to_uint8_images(t)[0]
    return Image.fromarray(arr)


def _tensor_batch_to_pils(t: torch.Tensor) -> List[Image.Image]:
    arrs = tensor_to_uint8_images(t)
    return [Image.fromarray(arrs[i]) for i in range(arrs.shape[0])]


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_cards_html(items: List[Tuple[str, Optional[Image.Image], str]], cols: int = 2) -> str:
    """Render output images as inline base64 HTML cards (100% proxy-safe on Google Colab)."""
    cards = []
    for title, img, subtitle in items:
        if img is not None:
            body = (
                f'<img src="{_pil_to_b64(img)}" '
                f'style="width:100%;aspect-ratio:1/1;object-fit:contain;border-radius:8px;display:block;" />'
            )
        else:
            body = (
                '<div style="width:100%;aspect-ratio:1/1;display:flex;align-items:center;'
                'justify-content:center;background:#f1f5f9;color:#64748b;border-radius:8px;'
                'font-size:13px;">Chưa có checkpoint</div>'
            )
        sub_html = f'<div style="font-size:12px;color:#475569;margin-top:4px;">{subtitle}</div>' if subtitle else ""
        cards.append(
            f'<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:10px;">'
            f'<div style="font-weight:700;font-size:13px;color:#0f172a;margin-bottom:6px;">{title}</div>'
            f"{body}{sub_html}</div>"
        )
    return (
        f'<div style="display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:12px;">'
        + "".join(cards)
        + "</div>"
    )


def _load_stage2_models(stage2_dir: Path, image_size: int, device: torch.device) -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}

    # 1. cVAE
    cvae_ckpt = stage2_dir / "cvae" / "checkpoints" / "best.pt"
    if not cvae_ckpt.exists():
        cvae_ckpt = stage2_dir / "cvae" / "checkpoints" / "latest.pt"
    if cvae_ckpt.exists():
        state = torch.load(cvae_ckpt, map_location=device)
        m = ConditionalConvVAE(latent_dim=128, base_channels=64, image_size=image_size).to(device)
        m.load_state_dict(state["model"])
        m.eval()
        loaded["cvae"] = m
        print(f"[Demo] Loaded cVAE from {cvae_ckpt}")

    # 2. cGAN
    cgan_ckpt = stage2_dir / "cgan" / "checkpoints" / "latest.pt"
    if cgan_ckpt.exists():
        state = torch.load(cgan_ckpt, map_location=device)
        m = ConditionalUNetGenerator(latent_dim=64, base_channels=64, image_size=image_size).to(device)
        m.load_state_dict(state["gen"])
        m.eval()
        loaded["cgan"] = m
        print(f"[Demo] Loaded cGAN from {cgan_ckpt}")

    # 3. cDDPM
    cddpm_ckpt = stage2_dir / "cddpm" / "checkpoints" / "latest.pt"
    if cddpm_ckpt.exists():
        state = torch.load(cddpm_ckpt, map_location=device)
        diff = build_conditional_ddpm(image_size=image_size, base_channels=64).to(device)
        if "ema" in state and "shadow" in state["ema"]:
            diff.model.load_state_dict(state["ema"]["shadow"])
        else:
            diff.model.load_state_dict(state["unet"])
        diff.model.eval()
        loaded["cddpm"] = diff
        print(f"[Demo] Loaded cDDPM from {cddpm_ckpt}")

    return loaded


def _load_stage1_models(stage1_dir: Path, image_size: int, device: torch.device) -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}

    # 1. VAE
    vae_ckpt = stage1_dir / "vae_beta1" / "checkpoints" / "best.pt"
    if not vae_ckpt.exists():
        vae_ckpt = stage1_dir / "vae_beta1" / "checkpoints" / "latest.pt"
    if vae_ckpt.exists():
        state = torch.load(vae_ckpt, map_location=device)
        m = ConvVAE(latent_dim=256, base_channels=64, image_size=image_size).to(device)
        m.load_state_dict(state["model"])
        m.eval()
        loaded["vae"] = m
        print(f"[Demo] Loaded Stage-1 VAE from {vae_ckpt}")

    # 2. DCGAN
    gan_ckpt = stage1_dir / "dcgan" / "checkpoints" / "latest.pt"
    if gan_ckpt.exists():
        state = torch.load(gan_ckpt, map_location=device)
        m = DCGANGenerator(latent_dim=128, base_channels=64, image_size=image_size).to(device)
        m.load_state_dict(state["gen"])
        m.eval()
        loaded["dcgan"] = m
        print(f"[Demo] Loaded Stage-1 DCGAN from {gan_ckpt}")

    # 3. DDPM
    ddpm_ckpt = stage1_dir / "ddpm" / "checkpoints" / "latest.pt"
    if ddpm_ckpt.exists():
        state = torch.load(ddpm_ckpt, map_location=device)
        unet = CompactUNet(in_channels=3, out_channels=3, base_channels=64, image_size=image_size).to(device)
        if "ema" in state and "shadow" in state["ema"]:
            unet.load_state_dict(state["ema"]["shadow"])
        else:
            unet.load_state_dict(state["unet"])
        unet.eval()
        diff = GaussianDiffusion(unet, timesteps=1000, schedule="cosine").to(device)
        loaded["ddpm"] = diff
        print(f"[Demo] Loaded Stage-1 DDPM from {ddpm_ckpt}")

    return loaded


def _extract_canvas_rgb(editor_val: Any, image_size: int) -> Optional[np.ndarray]:
    if editor_val is None:
        return None
    if isinstance(editor_val, dict):
        img = editor_val.get("composite")
        if img is None:
            img = editor_val.get("background")
    else:
        img = editor_val
    if img is None:
        return None
    if isinstance(img, Image.Image):
        pil = img.convert("RGB")
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        pil = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB")
    if pil.size != (image_size, image_size):
        pil = pil.resize((image_size, image_size), Image.Resampling.NEAREST)
    return np.array(pil, dtype=np.uint8)


def _legend_html() -> str:
    chips = []
    for hex_c, label in zip(PALETTE_HEX, CLASS_NAMES_VI):
        chips.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;padding:3px 8px;'
            f'border-radius:6px;border:1px solid #cbd5e1;font-size:12px;margin:2px;">'
            f'<span style="width:14px;height:14px;border-radius:3px;background:{hex_c};'
            f'display:inline-block;border:1px solid #64748b;"></span>{label}</span>'
        )
    return '<div style="display:flex;flex-wrap:wrap;gap:4px;">' + "".join(chips) + "</div>"


def build_demo(stage1_dir: Path, stage2_dir: Path, image_size: int = 256) -> gr.Blocks:
    device = get_device()
    s2 = _load_stage2_models(stage2_dir, image_size, device)
    s1 = _load_stage1_models(stage1_dir, image_size, device)
    presets = build_preset_masks(image_size)
    preset_names = list(presets.keys())

    @torch.no_grad()
    def run_conditional(
        editor_val: Any, seed: int, ddim_steps: int, cfg_scale: float
    ) -> Tuple[str, str]:
        rgb = _extract_canvas_rgb(editor_val, image_size)
        if rgb is None:
            return (
                '<div style="padding:16px;color:#64748b;">Vui lòng vẽ lên bảng hoặc bấm Nạp Preset trước!</div>',
                "Chưa có bản vẽ đầu vào.",
            )

        mask_id = rgb_to_mask_id(rgb)
        quant_pil = Image.fromarray(mask_id_to_rgb(mask_id))
        mask_oh = mask_id_to_onehot(torch.from_numpy(mask_id), NUM_CLASSES).unsqueeze(0).to(device)

        timings = []
        out_cvae = out_cgan = out_cddpm = None
        ms_cvae = ms_cgan = ms_cddpm = "—"

        if "cvae" in s2:
            seed_everything(int(seed))
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            img = s2["cvae"].sample(mask_oh)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            out_cvae = _tensor_to_pil(img)
            ms_cvae = f"{ms:.1f} ms"
            timings.append(f"**cVAE:** `{ms_cvae}`")

        if "cgan" in s2:
            seed_everything(int(seed))
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            img = s2["cgan"].sample(mask_oh)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            out_cgan = _tensor_to_pil(img)
            ms_cgan = f"{ms:.1f} ms"
            timings.append(f"**cGAN:** `{ms_cgan}`")

        if "cddpm" in s2:
            seed_everything(int(seed))
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                img = s2["cddpm"].sample_ddim(
                    mask_oh,
                    steps=int(ddim_steps),
                    cfg_scale=float(cfg_scale),
                    eta=0.0,
                    dynamic_thresh=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            out_cddpm = _tensor_to_pil(img)
            ms_cddpm = f"{ms:.1f} ms (DDIM-{int(ddim_steps)}, CFG={cfg_scale:.1f})"
            timings.append(f"**cDDPM:** `{ms_cddpm}`")

        html = _render_cards_html(
            [
                ("Mask 8 màu lượng tử hóa", quant_pil, f"Đầu vào {image_size}×{image_size}"),
                ("cVAE (256×256)", out_cvae, f"Thời gian sinh: {ms_cvae}"),
                ("cGAN — Pix2Pix (256×256)", out_cgan, f"Thời gian sinh: {ms_cgan}"),
                ("cDDPM — CFG DDIM (256×256)", out_cddpm, f"Thời gian sinh: {ms_cddpm}"),
            ],
            cols=2,
        )
        status = " | ".join(timings) if timings else "Chưa tìm thấy checkpoint Giai đoạn 2 trong `--stage2_dir`."
        return html, status

    @torch.no_grad()
    def run_unconditional(
        seed_a: int, seed_b: int, num_frames: int, ddim_steps: int
    ) -> Tuple[str, str]:
        n = max(3, int(num_frames))
        alphas = [i / (n - 1) for i in range(n)]
        timings = []
        out_vae = out_gan = out_ddpm = None
        ms_vae = ms_gan = ms_ddpm = "—"

        if "vae" in s1:
            g1 = torch.Generator(device=device).manual_seed(int(seed_a))
            g2 = torch.Generator(device=device).manual_seed(int(seed_b))
            z1 = torch.randn((s1["vae"].latent_dim,), generator=g1, device=device)
            z2 = torch.randn((s1["vae"].latent_dim,), generator=g2, device=device)
            z_batch = torch.stack([slerp(z1, z2, a) for a in alphas], dim=0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            imgs = s1["vae"].decode(z_batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_vae = f"{(time.perf_counter() - t0) * 1000:.1f} ms ({n} ảnh)"
            timings.append(f"**Conv-VAE:** `{ms_vae}`")
            out_vae = _tensor_batch_to_pils(imgs)

        if "dcgan" in s1:
            g1 = torch.Generator(device=device).manual_seed(int(seed_a))
            g2 = torch.Generator(device=device).manual_seed(int(seed_b))
            z1 = torch.randn((s1["dcgan"].latent_dim,), generator=g1, device=device)
            z2 = torch.randn((s1["dcgan"].latent_dim,), generator=g2, device=device)
            z_batch = torch.stack([slerp(z1, z2, a) for a in alphas], dim=0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            imgs = s1["dcgan"](z_batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_gan = f"{(time.perf_counter() - t0) * 1000:.1f} ms ({n} ảnh)"
            timings.append(f"**DCGAN:** `{ms_gan}`")
            out_gan = _tensor_batch_to_pils(imgs)

        if "ddpm" in s1:
            g1 = torch.Generator(device=device).manual_seed(int(seed_a))
            g2 = torch.Generator(device=device).manual_seed(int(seed_b))
            n1 = torch.randn((3, image_size, image_size), generator=g1, device=device)
            n2 = torch.randn((3, image_size, image_size), generator=g2, device=device)
            noise_batch = torch.stack([slerp(n1, n2, a) for a in alphas], dim=0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                imgs = s1["ddpm"].sample_ddim(
                    (n, 3, image_size, image_size),
                    device,
                    steps=int(ddim_steps),
                    eta=0.0,
                    noise=noise_batch,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_ddpm = f"{(time.perf_counter() - t0) * 1000:.1f} ms ({n} ảnh · DDIM-{int(ddim_steps)})"
            timings.append(f"**DDPM:** `{ms_ddpm}`")
            out_ddpm = _tensor_batch_to_pils(imgs)

        html = _render_strip_html(
            [
                ("Conv-VAE (256×256) — Dải nội suy SLERP", f"Thời gian sinh: {ms_vae}", out_vae, alphas),
                ("DCGAN (256×256) — Dải nội suy SLERP", f"Thời gian sinh: {ms_gan}", out_gan, alphas),
                ("DDPM / DDIM (256×256) — Dải nội suy SLERP", f"Thời gian sinh: {ms_ddpm}", out_ddpm, alphas),
            ]
        )
        status = " | ".join(timings) if timings else "Chưa tìm thấy checkpoint Giai đoạn 1 trong `--stage1_dir`."
        return html, status

    def load_preset(name: str):
        arr = np.array(presets[name], dtype=np.uint8)
        return {"background": arr, "layers": [], "composite": arr}

    with gr.Blocks(title="Đề tài 4 — So sánh Mô hình Sinh Ảnh (VAE / GAN / DDPM)") as demo:
        gr.Markdown(
            "# Đề tài 4: Mô hình Sinh Ảnh Phong cảnh LHQ (256×256)\n"
            "So sánh trực tiếp **VAE · GAN · DDPM/DDIM** từ đầu theo khung *Generative Learning Trilemma*."
        )

        with gr.Tabs():
            # TAB 1: STAGE 2 SEMANTIC-TO-LANDSCAPE
            with gr.Tab("1. Quẹt màu ra Phong cảnh (Conditional)"):
                gr.HTML(_legend_html())
                with gr.Row():
                    with gr.Column(scale=1):
                        canvas = gr.ImageEditor(
                            label="Bảng vẽ Semantic (bấm Nạp Preset hoặc vẽ bằng 8 màu cọ)",
                            value=None,
                            type="numpy",
                            brush=gr.Brush(colors=PALETTE_HEX, default_color="#87CEEB", default_size=28),
                            canvas_size=(image_size, image_size),
                            fixed_canvas=True,
                        )
                        with gr.Row():
                            preset_dd = gr.Dropdown(
                                choices=preset_names, value=preset_names[1], label="Nạp bản vẽ mẫu (Preset)"
                            )
                            preset_btn = gr.Button("Nạp Preset")
                        with gr.Row():
                            seed_in = gr.Number(value=42, precision=0, label="Seed (nhiễu z)")
                            rand_seed_btn = gr.Button("Đổi Seed ngẫu nhiên")
                        with gr.Row():
                            steps_sl = gr.Slider(20, 100, value=50, step=10, label="DDIM Steps (cDDPM)")
                            cfg_sl = gr.Slider(1.0, 4.0, value=2.0, step=0.25, label="CFG Scale (cDDPM)")
                        gen_btn = gr.Button("Sinh ảnh phong cảnh (cVAE vs cGAN vs cDDPM)", variant="primary")

                    with gr.Column(scale=2):
                        cond_gallery = gr.HTML(
                            '<div style="padding:24px;text-align:center;color:#64748b;border:1px dashed #cbd5e1;border-radius:10px;">'
                            'Bấm <b>Nạp Preset</b> hoặc vẽ trực tiếp rồi nhấn <b>Sinh ảnh phong cảnh</b>.</div>'
                        )
                        cond_status = gr.Markdown("Sẵn sàng.")

                preset_btn.click(load_preset, inputs=[preset_dd], outputs=[canvas])
                rand_seed_btn.click(lambda: random.randint(0, 999999), outputs=[seed_in])
                gen_btn.click(
                    run_conditional,
                    inputs=[canvas, seed_in, steps_sl, cfg_sl],
                    outputs=[cond_gallery, cond_status],
                )

            # TAB 2: STAGE 1 UNCONDITIONAL & INTERPOLATION
            with gr.Tab("2. Sinh ngẫu nhiên & Nội suy (Unconditional)"):
                gr.Markdown(
                    "Hiển thị trực tiếp **ảnh đầu (Seed A · viền xanh dương)** → các bước chuyển tiếp SLERP → "
                    "**ảnh đích (Seed B · viền xanh lá)** cho cả 3 mô hình Giai đoạn 1."
                )
                with gr.Row():
                    s1_seed_a = gr.Number(value=42, precision=0, label="Seed A (α = 0.0)")
                    s1_seed_b = gr.Number(value=123, precision=0, label="Seed B (α = 1.0)")
                    s1_num_frames = gr.Slider(3, 7, value=5, step=2, label="Số khung nội suy (SLERP)")
                    s1_steps = gr.Slider(20, 100, value=50, step=10, label="DDIM Steps")
                with gr.Row():
                    s1_rand_btn = gr.Button("Đổi cặp Seed ngẫu nhiên")
                    s1_gen_btn = gr.Button("Sinh dải nội suy (VAE vs DCGAN vs DDPM)", variant="primary")
                s1_gallery = gr.HTML(
                    '<div style="padding:24px;text-align:center;color:#64748b;border:1px dashed #cbd5e1;border-radius:10px;">'
                    'Bấm <b>Sinh dải nội suy</b> để xem ảnh Seed A → chuyển tiếp → Seed B của cả 3 mô hình Giai đoạn 1.</div>'
                )
                s1_status = gr.Markdown("Sẵn sàng.")

                s1_rand_btn.click(
                    lambda: (random.randint(0, 999999), random.randint(0, 999999)),
                    outputs=[s1_seed_a, s1_seed_b],
                )
                s1_gen_btn.click(
                    run_unconditional,
                    inputs=[s1_seed_a, s1_seed_b, s1_num_frames, s1_steps],
                    outputs=[s1_gallery, s1_status],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for Topic 4.")
    parser.add_argument("--stage1_dir", type=str, default="outputs")
    parser.add_argument("--stage2_dir", type=str, default="outputs_cond")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_demo(Path(args.stage1_dir), Path(args.stage2_dir), image_size=args.image_size)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
