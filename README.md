# So sánh VAE, GAN và Diffusion trên ảnh phong cảnh LHQ 256×256: từ sinh không điều kiện đến sinh từ mặt nạ ngữ nghĩa

**Đặng Quang Minh** (MSV: 24022397) · **Trương Ái Linh** (MSV: 24022386)  
Nhóm 02 — Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (UET-VNU)  
`{24022397, 24022386}@vnu.edu.vn`

Bài tập lớn môn **Học sâu** — Đề tài 4: Mô hình sinh ảnh (VAE, GAN, Diffusion). Tài liệu nộp kèm trong repo: [Báo cáo cuối kỳ (`Nhom02_DeTai04.pdf`)](docs/Nhom02_DeTai04.pdf) và [Slide thuyết trình (`Nhom02_DeTai04_Slides.pdf`)](docs/Nhom02_DeTai04_Slides.pdf).

| Giai đoạn | Notebook Google Colab | Nhật ký huấn luyện (W&B) |
|---|---|---|
| **Giai đoạn 1 — Unconditional (`VAE · DCGAN · DDPM`)** | [![Open Stage 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_runner.ipynb) | [W&B: `dl-topic4`](https://forge.coreweave.com/wandb/minhdangquang242006-uet-/dl-topic4/overview) |
| **Giai đoạn 2 — Conditional Semantic-to-Landscape (`cVAE · cGAN · cDDPM` + demo Gradio)** | [![Open Stage 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_cond_runner.ipynb) | [W&B: `dl-topic4-cond`](https://forge.coreweave.com/wandb/minhdangquang242006-uet-/dl-topic4-cond/overview) |

**Dữ liệu, trọng số (`.pt`) và ảnh kết quả trên Google Drive:** [DL_Topic4_LHQ256 (Google Drive)](https://drive.google.com/drive/folders/15k4Kniqp62Onmam_PIvoxfBusIKtO1Fr?usp=drive_link) (cấu trúc thư mục xem trong `README.txt` trên Drive)


## Tổng quan

Nhóm tự cài đặt từ đầu bằng PyTorch 3 họ mô hình sinh ảnh — **bộ tự mã hóa biến phân (VAE)**, **mạng sinh đối nghịch (GAN)** và **mô hình khuếch tán (DDPM/DDIM)** — rồi huấn luyện và đánh giá trên cùng tập ảnh phong cảnh **LHQ (`256×256`, 15.000 ảnh: 10k train / 1k val / 4k test)** trên **Google Colab Pro (NVIDIA L4 GPU, 22.5 GB VRAM)**. Kết quả được phân tích theo **Generative Learning Trilemma** *(chất lượng ảnh, độ phủ phân phối và tốc độ sinh)* qua hai giai đoạn:
1. **Giai đoạn 1 (Unconditional):** `Conv-VAE`, `DCGAN (Hinge + TTUR)`, `DDPM/DDIM (Min-SNR-γ=5)`, đối chiếu với mô hình pretrained `crab27/ddpm-landscape` (114M tham số).
2. **Giai đoạn 2 (Conditional Semantic-to-Landscape):** sinh ảnh từ mặt nạ ngữ nghĩa (*semantic mask*) 8 lớp với `cVAE`, `cGAN (Pix2Pix U-Net + PatchGAN)`, `cDDPM (CFG + Dynamic Thresholding)`, kèm ứng dụng vẽ phong cảnh 8 màu bằng **Gradio**.

> **Lưu ý:** tên repo còn hậu tố `lhq64` do giai đoạn thử nghiệm đầu dùng ảnh `64×64`; toàn bộ kết quả chính thức bên dưới đều ở `256×256`.

---

## 1. Kết quả thực nghiệm chính (256×256, 4.000 ảnh sinh so với 4.000 ảnh test, NVIDIA L4)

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

Thời gian huấn luyện thuần (không gồm bước sinh ảnh): Conv-VAE 30 phút · DCGAN 37 phút · DDPM 6.2 giờ.

### Giai đoạn 2 — Sinh ảnh có điều kiện từ mặt nạ ngữ nghĩa 8 lớp

| Mô hình | FID (↓) | KID (↓) | mIoU (↑) | Pixel Acc (↑) | Cond-LPIPS (↑) | Tốc độ (ms/ảnh) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **cVAE** (60 ep, 7.6M) | 192.29 | 0.2220 | 0.261 | 68.6% | 0.344 | **39.42** | **2,026** |
| **cGAN — Pix2Pix** (60 ep, 15.3M · 12.5M G) | 110.70 | 0.0965 | 0.414 | 76.2% | 0.137 | 42.10 | 2,087 |
| **cDDPM — CFG=2.0, DDIM-50** (100 ep, 13.1M) | **33.60** | **0.0136** | **0.416** | **81.6%** | **0.520** | 808.62 | 11,736 |

Thời gian huấn luyện thuần: cVAE 49 phút · cGAN 1.4 giờ · cDDPM 5.3 giờ.

**Giao thức đánh giá:**
- FID, KID, Precision/Recall: 4.000 ảnh sinh so với 4.000 ảnh test. Precision/Recall và kiểm tra ảnh gần nhất dùng đặc trưng Inception-v3.
- **Intra-LPIPS** (Giai đoạn 1): khoảng cách LPIPS (AlexNet) trung bình trên 1.000 cặp ảnh sinh chọn ngẫu nhiên.
- **mIoU / Pixel Acc** (Giai đoạn 2): SegFormer-ADE20K phân đoạn lại ảnh sinh trên 1.000 ảnh test đầu tiên, so với mask đầu vào. Đây cũng là mô hình đã tạo mask, nên điểm có thể lệch theo đặc điểm của SegFormer.
- **Cond-LPIPS** (Giai đoạn 2): LPIPS trung bình giữa 5 ảnh sinh từ 5 seed trên cùng một mask, tính trên 50 mask.
- **Peak VRAM** là đỉnh bộ nhớ GPU khi huấn luyện; **ms/ảnh** đo khi sinh ảnh, với batch size sinh ảnh khác nhau giữa các mô hình.
- FID Giai đoạn 2 không so trực tiếp được với Giai đoạn 1: mask lấy từ chính ảnh test nên bố cục ảnh sinh đã khớp sẵn với tập test.
- Mỗi mô hình chỉ huấn luyện một lần (`seed=42`), chưa có khoảng tin cậy.

---

## 2. Cấu trúc thư mục

```text
.
├── notebooks/
│   ├── colab_runner.ipynb           # Notebook Google Colab — Giai đoạn 1 (Unconditional)
│   └── colab_cond_runner.ipynb      # Notebook Google Colab — Giai đoạn 2 (Conditional + demo Gradio)
├── scripts/
│   ├── prepare_data.py              # Tải dạng stream 15k ảnh từ larrygzlb1994/lhq_256, chia 10k/1k/4k (PNG 256x256)
│   ├── extract_masks.py             # Trích xuất 15k mask ngữ nghĩa 8 lớp bằng SegFormer-ADE20K
│   └── generate_reference.py        # Sinh 4.000 ảnh 256x256 từ mô hình pretrained crab27/ddpm-landscape
├── src/
│   ├── data.py                      # Dataset & DataLoader cho Giai đoạn 1
│   ├── data_cond.py                 # Dataset cặp (ảnh, mask 8 lớp) cho Giai đoạn 2
│   ├── semantic.py                  # Bảng 8 màu, ánh xạ 150 nhãn ADE20K về 8 lớp, 6 mask mẫu
│   ├── utils.py                     # Seed, EMA có warmup, checkpoint, nội suy SLERP, logger (JSONL/TB/W&B)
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
├── eval.py                          # Đánh giá Giai đoạn 1: FID, KID, Precision/Recall, Intra-LPIPS, kiểm tra ảnh gần nhất
├── train_cvae.py                    # Huấn luyện & lấy mẫu cVAE (Giai đoạn 2)
├── train_cgan.py                    # Huấn luyện & lấy mẫu cGAN Pix2Pix (Giai đoạn 2)
├── train_cddpm.py                   # Huấn luyện & lấy mẫu cDDPM + CFG DDIM (Giai đoạn 2)
├── eval_cond.py                     # Đánh giá Giai đoạn 2: FID, KID, mIoU, Pixel Acc, Cond-LPIPS
├── app_gradio.py                    # Ứng dụng demo tương tác 2 tab (Gradio)
└── requirements.txt
```

---

## 3. Cài đặt môi trường và tái tạo kết quả (Google Colab Pro, NVIDIA L4)

Cách nhanh nhất là mở trực tiếp 2 notebook ở đầu trang trên **Google Colab (GPU L4)**. Nếu chạy qua CLI:

```bash
pip install -r requirements.txt
```

### Giai đoạn 1 — Unconditional (`256×256`)

**Bước 1: Chuẩn bị dữ liệu LHQ `256×256` (15.000 ảnh từ các shard Parquet trên Hugging Face):**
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
    --min_snr_gamma 5.0 --sampler ddim --sample_steps 50 --num_gen 4000 --gen_batch_size 32 --amp
```

**Bước 3: Ablation số bước DDIM (20 / 100 / 250), sinh ảnh từ mô hình pretrained và đánh giá:**
```bash
for STEPS in 20 100 250; do
  python train_ddpm.py --data_dir data/lhq256_15k --out_dir outputs/ddpm_ddim_${STEPS} \
      --image_size 256 --eval_only --checkpoint outputs/ddpm/checkpoints/latest.pt \
      --sampler ddim --sample_steps ${STEPS} --num_gen 4000 --gen_batch_size 32 --amp
done

python scripts/generate_reference.py --model_id crab27/ddpm-landscape \
    --out_dir outputs/ref_pretrained_ddpm_lhq --image_size 256 --num_gen 4000 --num_inference_steps 50 --batch_size 64

for RUN in vae_beta1 dcgan ddpm ddpm_ddim_20 ddpm_ddim_100 ddpm_ddim_250 ref_pretrained_ddpm_lhq; do
  python eval.py --real_dir data/lhq256_15k/test --train_dir data/lhq256_15k/train \
      --gen_dir outputs/${RUN}/generated --timing_json outputs/${RUN}/sampling_stats.json \
      --out_dir outputs/${RUN}/eval
done
```

### Giai đoạn 2 — Conditional Semantic-to-Landscape (`256×256`) và demo Gradio

```bash
# 1. Trích xuất 15.000 mask ngữ nghĩa 8 lớp (SegFormer-ADE20K)
python scripts/extract_masks.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks --image_size 256 --amp

# 2. Huấn luyện cVAE (60 ep), cGAN Pix2Pix (60 ep), cDDPM + CFG (100 ep)
python train_cvae.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cvae --image_size 256 --epochs 60 --batch_size 64 --lr 3e-4 --latent_dim 128 --amp
python train_cgan.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cgan --image_size 256 --epochs 60 --batch_size 32 --lr_g 1e-4 --lr_d 4e-4 --lambda_l1 15.0 --amp
python train_cddpm.py --data_dir data/lhq256_15k --mask_dir data/lhq256_15k_masks \
    --out_dir outputs_cond/cddpm --image_size 256 --epochs 100 --batch_size 32 --lr 2e-4 \
    --min_snr_gamma 5.0 --p_uncond 0.1 --cfg_scale 2.0 --sample_steps 50 --amp

# 3. Đánh giá Giai đoạn 2
for RUN in cvae cgan cddpm; do
  python eval_cond.py --real_dir data/lhq256_15k/test --mask_dir data/lhq256_15k_masks/test \
      --gen_dir outputs_cond/${RUN}/generated --mm_dir outputs_cond/${RUN}/multimodal \
      --timing_json outputs_cond/${RUN}/sampling_stats.json --out_dir outputs_cond/${RUN}/eval
done

# 4. Khởi chạy demo Gradio 2 tab
python app_gradio.py --stage1_dir outputs --stage2_dir outputs_cond --image_size 256
```

---

## 4. Phần tự cài đặt và thư viện bên ngoài
- **Tự cài đặt từ đầu:** Toàn bộ kiến trúc và vòng huấn luyện của `ConvVAE`, `DCGAN`, `DDPM/DDIM` (Giai đoạn 1) và `ConditionalConvVAE`, `ConditionalUNetGenerator` + `PatchGANDiscriminator`, `ConditionalGaussianDiffusion` (Giai đoạn 2) trong `src/models/` và `train_*.py`.
- **Thư viện & mô hình hỗ trợ bên ngoài:** `PyTorch`/`torchvision`, `torch-fidelity` (FID/KID), `lpips` (LPIPS), `datasets` (stream LHQ256), `diffusers` (chỉ dùng để sinh ảnh từ mô hình pretrained trong `generate_reference.py`), `transformers` (SegFormer-ADE20K trích xuất nhãn giả (*pseudo-mask*) và đo mIoU), `gradio` (giao diện demo).
