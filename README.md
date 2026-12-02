# Đề tài 4: So sánh Mô hình Sinh Ảnh — VAE, DCGAN và DDPM trên LHQ (256×256)

[![Stage 1 (Unconditional) in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_runner.ipynb)
[![Stage 2 (Conditional + Demo) in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MinhCYB/generative-models-lhq64/blob/main/notebooks/colab_cond_runner.ipynb)

Bài tập lớn môn **Học sâu** (Đề tài 4): Tự cài đặt từ đầu 3 họ mô hình sinh ảnh (**Conv-VAE**, **DCGAN**, **DDPM/DDIM**) bằng PyTorch trên cùng một tập dữ liệu ảnh phong cảnh **LHQ (`256×256`, hỗ trợ linh hoạt `64/128/256`)**, và đánh giá có kiểm soát theo khung lý thuyết **Generative Learning Trilemma** *(Chất lượng ảnh – Độ đa dạng – Tốc độ sinh)*.

---

## 1. Cấu trúc thư mục

```text
.
├── notebooks/
│   └── colab_runner.ipynb       # Notebook chạy trọn gói trên Google Colab
├── scripts/
│   ├── prepare_data.py          # Stream 15k ảnh từ yaboidimsum/LHQ256 -> chia 10k/1k/4k (64x64 PNG)
│   └── generate_reference.py    # Sinh 4,000 ảnh 64x64 từ pretrained LHQ-256 (Reference Upper-Bound)
├── src/
│   ├── data.py                  # Dataset & DataLoader chuẩn hóa cho cả 3 mô hình
│   ├── utils.py                 # Seed, EMA, checkpoint, logger (TensorBoard/W&B), vẽ lưới ảnh
│   └── models/
│       ├── vae.py               # Convolutional Beta-VAE (64x64)
│       ├── dcgan.py             # DCGAN Generator & Discriminator (64x64)
│       └── ddpm.py              # UNet nhỏ + DDPM (1000 bước) & DDIM sampler
├── train_vae.py                 # Huấn luyện, sinh ảnh đánh giá & nội suy cho VAE
├── train_dcgan.py               # Huấn luyện, sinh ảnh đánh giá & nội suy cho DCGAN
├── train_ddpm.py                # Huấn luyện (EMA + AMP fp16), sinh ảnh DDPM/DDIM & nội suy
├── eval.py                      # Script đánh giá dùng chung: FID, KID, P&R, Intra-LPIPS, NN-check
└── requirements.txt
```

---

## 2. Cài đặt môi trường (Kaggle / Colab / Local)

```bash
pip install -r requirements.txt
```

---

## 3. Quy trình thực hiện & Tái tạo kết quả

### Bước 1: Chuẩn bị tập dữ liệu LHQ `64×64` (15.000 ảnh, ~150 MB)
Chạy 1 lần trên Kaggle/Colab để stream trực tiếp từ Hugging Face Parquet shards (`larrygzlb1994/lhq_256`), không cần tải bản gốc 155 GB:

```bash
python scripts/prepare_data.py \
    --source hf \
    --hf_dataset larrygzlb1994/lhq_256 \
    --out_dir data/lhq64_15k \
    --num_train 10000 --num_val 1000 --num_test 4000 \
    --image_size 64 --seed 42
```

*(Khuyên dùng: sau khi chạy xong trên Kaggle, lưu `data/lhq64_15k` thành một Kaggle Dataset riêng để mount lại trong 5 giây cho mọi lần train sau).*

### Bước 2: Huấn luyện 3 mô hình tự cài đặt
Mọi script đều hỗ trợ `--amp` (fp16), `--resume` (khôi phục checkpoint khi hết session Kaggle), `--log_dir` (TensorBoard) và `--wandb_project` (Weights & Biases).

**1. Conv-VAE (~15–25 phút trên Kaggle T4):**
```bash
python train_vae.py \
    --data_dir data/lhq64_15k \
    --out_dir outputs/vae_beta1 \
    --epochs 80 --batch_size 128 --lr 3e-4 --beta 1.0 --amp \
    --num_gen 4000
```

**2. DCGAN (~30–50 phút trên Kaggle T4):**
```bash
python train_dcgan.py \
    --data_dir data/lhq64_15k \
    --out_dir outputs/dcgan \
    --epochs 100 --batch_size 128 --lr 2e-4 --spectral_norm --amp \
    --num_gen 4000
```

**3. DDPM nhỏ + DDIM (~2–3.5 giờ trên Kaggle T4):**
```bash
python train_ddpm.py \
    --data_dir data/lhq64_15k \
    --out_dir outputs/ddpm \
    --epochs 150 --batch_size 64 --lr 2e-4 --amp \
    --num_gen 4000 --sample_steps 50 --sampler ddim
```

*Chạy ablation tốc độ–chất lượng cho DDIM (không cần train lại, dùng checkpoint đã lưu):*
```bash
for STEPS in 20 50 100 250; do
  python train_ddpm.py \
      --data_dir data/lhq64_15k \
      --out_dir outputs/ddpm_ddim_${STEPS} \
      --eval_only --checkpoint outputs/ddpm/checkpoints/latest.pt \
      --num_gen 4000 --sample_steps ${STEPS} --sampler ddim --amp
done
```

### Bước 3: Sinh ảnh mốc tham chiếu (Reference Upper-Bound từ Pretrained Paper)
```bash
python scripts/generate_reference.py \
    --model_id crab27/ddpm-landscape \
    --out_dir outputs/ref_pretrained_ddpm_lhq256_to_64 \
    --num_gen 4000 --num_inference_steps 50 --batch_size 32
```

### Bước 4: Đánh giá thống nhất bằng `eval.py`
Chấm điểm mọi mô hình qua cùng một thước đo (`FID`, `KID`, `Precision`, `Recall`, `Intra-LPIPS`, lưới `8×8`, kiểm tra `Nearest-Neighbor`):

```bash
python eval.py \
    --real_dir data/lhq64_15k/test \
    --train_dir data/lhq64_15k/train \
    --gen_dir outputs/ddpm/generated \
    --timing_json outputs/ddpm/sampling_stats.json \
    --out_dir outputs/ddpm/eval
```

---

## 4. Giai đoạn 2: Mở rộng Conditional Semantic-to-Landscape (256×256) & Demo Gradio

- **Trích xuất nhãn 8 màu tự động (`scripts/extract_masks.py`):** Dùng pretrained `nvidia/segformer-b2-finetuned-ade-512-512` ánh xạ 150 lớp ADE20K về 8 lớp phong cảnh cơ bản (*Trời, Nước, Núi, Cây, Cỏ, Đất/Cát, Công trình, Khác*).
- **3 mô hình Conditional tự cài đặt từ đầu:** `cVAE` (`src/models/cvae.py`), `cGAN` Pix2Pix U-Net + PatchGAN (`src/models/cgan.py`), `cDDPM` với Classifier-Free Guidance & Dynamic Thresholding (`src/models/cddpm.py`).
- **Đánh giá Giai đoạn 2 (`eval_cond.py`):** FID, KID, Semantic Alignment (`mIoU`, `Pixel Accuracy`) và Multi-modal Diversity (`Cond-LPIPS` trên 5 seed / 1 mask).
- **Demo tương tác (`app_gradio.py`):** 2 Tab — vẽ trực tiếp 8 màu cọ so sánh `cVAE | cGAN | cDDPM` và sinh/nội suy Giai đoạn 1.

## 5. Ghi chú phần tự cài đặt vs Thư viện
- **Nhóm tự cài đặt từ đầu:** Toàn bộ kiến trúc và vòng huấn luyện của `ConvVAE`, `DCGAN`, `DDPM/DDIM` (Giai đoạn 1) và `ConditionalConvVAE`, `ConditionalUNetGenerator` + `PatchGANDiscriminator`, `ConditionalGaussianDiffusion` (Giai đoạn 2) trong `src/models/` và `train_*.py`.
- **Thư viện bên ngoài:** `PyTorch`/`torchvision`, `torch-fidelity` (FID/KID), `lpips` (LPIPS), `datasets` (stream LHQ256), `diffusers` (chỉ dùng cho mốc tham chiếu pretrained `generate_reference.py`), `transformers` (SegFormer-ADE20K trích xuất pseudo-mask & đo mIoU), `gradio` (giao diện demo).
