# Đề tài 4: So sánh Mô hình Sinh Ảnh — VAE, GAN và DDPM/DDIM trên LHQ (256×256)

| Giai đoạn | Notebook Google Colab | Nhật ký huấn luyện (W&B) |
|---|---|---|
| **Giai đoạn 1 — Unconditional (`VAE · DCGAN · DDPM`)** | [![Open Stage 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_runner.ipynb) | [W&B: `dl-topic4`](https://forge.coreweave.com/wandb/minhdangquang242006-uet-/dl-topic4/overview) |
| **Giai đoạn 2 — Conditional Semantic-to-Landscape (`cVAE · cGAN · cDDPM` + Gradio Demo)** | [![Open Stage 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_cond_runner.ipynb) | [W&B: `dl-topic4-cond`](https://forge.coreweave.com/wandb/minhdangquang242006-uet-/dl-topic4-cond/overview) |

**Kho lưu trữ dữ liệu, trọng số (`.pt`) & ảnh kết quả trên Google Drive:** [DL_Topic4_LHQ256 (Google Drive)](https://drive.google.com/drive/folders/15k4Kniqp62Onmam_PIvoxfBusIKtO1Fr?usp=drive_link)

<details>
<summary><b>Cấu trúc thư mục Google Drive (<code>DL_Topic4_LHQ256</code>)</b></summary>

```text
DL_Topic4_LHQ256/
├── lhq256_15k.tar                 # 15,000 ảnh LHQ 256×256 đã tiền xử lý & chia 10k/1k/4k (1.35 GB)
├── lhq256_15k_masks.tar           # 15,000 semantic mask 8 lớp trích xuất bằng SegFormer-ADE20K (29.2 MB)
├── mask_preview_pairs.png         # Ảnh xem trước cặp (ảnh thật – semantic mask 8 màu)
├── outputs/                       # Giai đoạn 1 (Unconditional Full — 4,000 ảnh test)
│   ├── vae_beta1/                 #   Conv-VAE (checkpoints/best.pt, eval/metrics.json, ảnh sinh & nội suy)
│   ├── dcgan/                     #   DCGAN Hinge+TTUR (checkpoints/latest.pt, eval/metrics.json, ảnh sinh)
│   ├── ddpm/                      #   DDPM/DDIM-50 (checkpoints/latest.pt, eval/metrics.json, ảnh sinh)
│   ├── ddpm_ddim_{20,100,250}/    #   Kết quả Ablation tốc độ–chất lượng theo số bước DDIM
│   └── ref_pretrained_ddpm_lhq/   #   4,000 ảnh & metrics mốc đối chiếu Pretrained (crab27/ddpm-landscape)
├── outputs_cond/                  # Giai đoạn 2 (Conditional Full — 4,000 ảnh test)
│   ├── cvae/                      #   Conditional VAE (checkpoints/best.pt, eval/metrics.json, comparison/multimodal)
│   ├── cgan/                      #   Conditional GAN Pix2Pix (checkpoints/latest.pt, eval/metrics.json, ...)
│   └── cddpm/                     #   Conditional DDPM + CFG (checkpoints/latest.pt, eval/metrics.json, ...)
├── outputs_cond_pilot/            # Bản chạy thử nghiệm nhanh Giai đoạn 2 (15 epoch, 512 ảnh test)
├── stage1_report_assets.zip       # Gói tổng hợp nhẹ log, metrics & bảng ảnh Giai đoạn 1 (117.9 MB)
└── stage2_report_assets.zip       # Gói tổng hợp nhẹ log, metrics & bảng ảnh Giai đoạn 2 (14.8 MB)
```

</details>

Bài tập lớn môn **Học sâu** (Đề tài 4): Tự cài đặt từ đầu 3 họ mô hình sinh ảnh (**VAE**, **GAN**, **Diffusion — DDPM/DDIM**) bằng PyTorch trên cùng bộ dữ liệu ảnh phong cảnh **LHQ (`256×256`, 15.000 ảnh: 10k train / 1k val / 4k test)**, huấn luyện trên **Google Colab Pro (NVIDIA L4 GPU — 22.5 GB VRAM)**, và phân tích có kiểm soát theo khung lý thuyết **Generative Learning Trilemma** *(Chất lượng ảnh – Độ đa dạng – Tốc độ sinh)* ở cả hai bài toán:
1. **Giai đoạn 1 (Unconditional):** `Conv-VAE`, `DCGAN (Hinge + TTUR)`, `DDPM/DDIM (Min-SNR-γ=5)` + đối chiếu với mốc tham chiếu Pretrained (`crab27/ddpm-landscape`).
2. **Giai đoạn 2 (Conditional Semantic-to-Landscape & Demo tương tác):** `cVAE`, `cGAN (Pix2Pix U-Net + PatchGAN)`, `cDDPM (CFG + Dynamic Thresholding)` kèm ứng dụng vẽ phong cảnh 8 màu trực quan bằng **Gradio**.

---

## 1. Kết quả thực nghiệm chính (256×256, 4.000 Real vs 4.000 Gen, NVIDIA L4)

### Giai đoạn 1 — Sinh ảnh không điều kiện (Unconditional)

| Mô hình | FID (↓) | KID (↓) | Precision (↑) | Recall (↑) | Intra-LPIPS (↑) | Tốc độ (ms/ảnh) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Conv-VAE** (80 ep, 10.7M) | 280.14 | 0.3297 | 0.003 | 0.000 | 0.459 | 36.89 | 1,248 |
| **DCGAN — Hinge + TTUR** (100 ep, 5.4M · 2.6M G) | 81.30 | 0.0559 | 0.407 | 0.077 | 0.747 | **34.77** | **1,030** |
| **DDPM — DDIM-20** (120 ep, 13.1M) | 78.95 | 0.0455 | 0.615 | 0.234 | 0.770 | 184.61 | 11,539 |
| **DDPM — DDIM-50** *(Pareto)* | 69.93 | 0.0394 | 0.656 | **0.272** | 0.782 | 392.15 | 11,539 |
| **DDPM — DDIM-100** | 67.84 | 0.0382 | 0.658 | 0.271 | **0.788** | 739.67 | 11,539 |
| **DDPM — DDIM-250** | **65.16** | **0.0360** | **0.669** | 0.264 | 0.784 | 1,787.68 | 11,539 |
| *Ref. Pretrained (`crab27/ddpm-landscape`, 114M, 90k ảnh)* | *24.82* | *0.0093* | *0.695* | *0.549* | *0.718* | *1,574.04* | *—* |

### Giai đoạn 2 — Sinh ảnh có điều kiện Semantic-to-Landscape (8 lớp)

| Mô hình | FID (↓) | KID (↓) | mIoU (↑) | Pixel Acc (↑) | Cond-LPIPS (↑) | Tốc độ (ms/ảnh) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **cVAE** (60 ep, 7.6M) | 192.29 | 0.2220 | 0.261 | 68.6% | 0.344 | **39.42** | **2,026** |
| **cGAN — Pix2Pix** (60 ep, 15.3M · 12.5M G) | 110.70 | 0.0965 | 0.414 | 76.2% | 0.137 | 42.10 | 2,087 |
| **cDDPM — CFG=2.0, DDIM-50** (100 ep, 13.1M) | **33.60** | **0.0136** | **0.416** | **81.6%** | **0.520** | 808.62 | 11,736 |

---

## 2. Cấu trúc thư mục

```text
.
├── notebooks/
│   ├── colab_runner.ipynb           # Notebook Google Colab — Giai đoạn 1 (Unconditional)
│   └── colab_cond_runner.ipynb      # Notebook Google Colab — Giai đoạn 2 (Conditional + Gradio Demo)
├── scripts/
│   ├── prepare_data.py              # Stream 15k ảnh từ larrygzlb1994/lhq_256 -> chia 10k/1k/4k (256x256 PNG)
│   ├── extract_masks.py             # Trích xuất 15k semantic mask 8 lớp bằng SegFormer-ADE20K
│   └── generate_reference.py        # Sinh 4,000 ảnh 256x256 từ pretrained crab27/ddpm-landscape
├── src/
│   ├── data.py                      # Dataset & DataLoader cho Giai đoạn 1
│   ├── data_cond.py                 # Paired (Image, 8-class Semantic Mask) Dataset cho Giai đoạn 2
│   ├── semantic.py                  # Bảng 8 màu phong cảnh, ánh xạ ADE20K -> 8 lớp & 6 preset mẫu
│   ├── utils.py                     # Seed, EMA (warmup), checkpoint, SLERP, logger (JSONL/TB/W&B)
│   └── models/
│       ├── vae.py                   # ConvVAE (64/128/256)
│       ├── dcgan.py                 # DCGAN Generator (Upsample+Conv2d) & Discriminator (Spectral Norm)
│       ├── ddpm.py                  # CompactUNet (~13M) + GaussianDiffusion (Cosine, Min-SNR-γ, DDIM)
│       ├── cvae.py                  # ConditionalConvVAE (mask-conditioned)
│       ├── cgan.py                  # ConditionalUNetGenerator (Pix2Pix) + PatchGANDiscriminator
│       └── cddpm.py                 # ConditionalGaussianDiffusion (CFG + Imagen Dynamic Thresholding)
├── train_vae.py                     # Huấn luyện & lấy mẫu Conv-VAE
├── train_dcgan.py                   # Huấn luyện & lấy mẫu DCGAN (Hinge + TTUR)
├── train_ddpm.py                    # Huấn luyện & lấy mẫu DDPM/DDIM + Ablation số bước
├── eval.py                          # Đánh giá Giai đoạn 1: FID, KID, P&R, Intra-LPIPS, NN-check
├── train_cvae.py                    # Huấn luyện & lấy mẫu cVAE (Giai đoạn 2)
├── train_cgan.py                    # Huấn luyện & lấy mẫu cGAN Pix2Pix (Giai đoạn 2)
├── train_cddpm.py                   # Huấn luyện & lấy mẫu cDDPM + CFG DDIM (Giai đoạn 2)
├── eval_cond.py                     # Đánh giá Giai đoạn 2: FID, KID, mIoU, Pixel Acc, Cond-LPIPS
├── app_gradio.py                    # Ứng dụng Demo tương tác 2 Tab (Gradio)
└── requirements.txt
```

---

## 3. Cài đặt môi trường & Tái tạo kết quả (Google Colab Pro — NVIDIA L4)

Cách nhanh nhất là mở trực tiếp 2 notebook ở đầu trang trên **Google Colab (GPU L4)**. Nếu chạy qua CLI:

```bash
pip install -r requirements.txt
```

### Giai đoạn 1 — Unconditional (`256×256`)

**Bước 1: Chuẩn bị dữ liệu LHQ `256×256` (15.000 ảnh từ Hugging Face Parquet shards):**
```bash
python scripts/prepare_data.py \
    --source hf --hf_dataset larrygzlb1994/lhq_256 \
    --out_dir data/lhq256_15k \
    --num_train 10000 --num_val 1000 --num_test 4000 \
    --image_size 256 --seed 42
```

**Bước 2: Huấn luyện 3 mô hình tự cài đặt** *(hỗ trợ `--amp`, `--resume`, `--wandb_project`)*:
```bash
# 1. Conv-VAE (80 epochs)
python train_vae.py --data_dir data/lhq256_15k --out_dir outputs/vae_beta1 \
    --image_size 256 --epochs 80 --batch_size 64 --lr 3e-4 --latent_dim 256 --beta 1.0 --num_gen 4000 --amp

# 2. DCGAN — Hinge Loss + TTUR + Spectral Norm (100 epochs)
python train_dcgan.py --data_dir data/lhq256_15k --out_dir outputs/dcgan \
    --image_size 256 --epochs 100 --batch_size 64 --lr_g 1e-4 --lr_d 4e-4 \
    --loss_type hinge --spectral_norm --num_gen 4000 --amp

# 3. DDPM nhỏ + Min-SNR-γ=5 + DDIM-50 (120 epochs)
python train_ddpm.py --data_dir data/lhq256_15k --out_dir outputs/ddpm \
    --image_size 256 --epochs 120 --batch_size 32 --grad_accum 1 --lr 2e-4 \
    --min_snr_gamma 5.0 --sampler ddim --sample_steps 50 --num_gen 4000 --amp
```

**Bước 3: Ablation số bước DDIM (20 / 100 / 250), Reference Pretrained & Đánh giá thống nhất:**
```bash
for STEPS in 20 100 250; do
  python train_ddpm.py --data_dir data/lhq256_15k --out_dir outputs/ddpm_ddim_${STEPS} \
      --image_size 256 --eval_only --checkpoint outputs/ddpm/checkpoints/latest.pt \
      --sampler ddim --sample_steps ${STEPS} --num_gen 4000 --amp
done

python scripts/generate_reference.py --model_id crab27/ddpm-landscape \
    --out_dir outputs/ref_pretrained_ddpm_lhq --image_size 256 --num_gen 4000 --num_inference_steps 50

python eval.py --real_dir data/lhq256_15k/test --train_dir data/lhq256_15k/train \
    --gen_dir outputs/ddpm/generated --timing_json outputs/ddpm/sampling_stats.json \
    --out_dir outputs/ddpm/eval
```

### Giai đoạn 2 — Conditional Semantic-to-Landscape (`256×256`) & Demo Gradio

```bash
# 1. Trích xuất 15,000 semantic mask 8 lớp (SegFormer-ADE20K)
python scripts/extract_masks.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks --image_size 256 --amp

# 2. Huấn luyện cVAE (60 ep), cGAN Pix2Pix (60 ep), cDDPM + CFG (100 ep)
python train_cvae.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cvae --image_size 256 --epochs 60 --batch_size 64 --lr 3e-4 --amp
python train_cgan.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cgan --image_size 256 --epochs 60 --batch_size 32 --lr_g 1e-4 --lr_d 4e-4 --lambda_l1 15.0 --amp
python train_cddpm.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cddpm --image_size 256 --epochs 100 --batch_size 32 --lr 2e-4 \
    --min_snr_gamma 5.0 --p_uncond 0.1 --cfg_scale 2.0 --sample_steps 50 --amp

# 3. Đánh giá thống nhất Giai đoạn 2
python eval_cond.py --real_dir data/lhq256_15k/test --mask_dir data/lhq256_15k_masks/test \
    --gen_dir outputs_cond/cddpm/generated --mm_dir outputs_cond/cddpm/multimodal \
    --timing_json outputs_cond/cddpm/sampling_stats.json --out_dir outputs_cond/cddpm/eval

# 4. Khởi chạy Demo Gradio 2 Tab
python app_gradio.py --stage1_dir outputs --stage2_dir outputs_cond --image_size 256
```

---

## 4. Ghi chú phần tự cài đặt vs Thư viện ngoài
- **Tự cài đặt từ đầu:** Toàn bộ kiến trúc và vòng huấn luyện của `ConvVAE`, `DCGAN`, `DDPM/DDIM` (Giai đoạn 1) và `ConditionalConvVAE`, `ConditionalUNetGenerator` + `PatchGANDiscriminator`, `ConditionalGaussianDiffusion` (Giai đoạn 2) trong `src/models/` và `train_*.py`.
- **Thư viện & mô hình hỗ trợ bên ngoài:** `PyTorch`/`torchvision`, `torch-fidelity` (FID/KID), `lpips` (LPIPS), `datasets` (stream LHQ256), `diffusers` (chỉ dùng cho mốc tham chiếu pretrained `generate_reference.py`), `transformers` (SegFormer-ADE20K trích xuất pseudo-mask & đo mIoU), `gradio` (giao diện demo).
