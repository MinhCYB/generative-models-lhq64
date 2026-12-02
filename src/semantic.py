"""8-class landscape semantic palette, ADE20K mapping, and mask conversion utilities."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

NUM_CLASSES = 8

CLASS_NAMES: List[str] = [
    "Other",      # 0
    "Sky",        # 1
    "Water",      # 2
    "Mountain",   # 3
    "Tree",       # 4
    "Grass",      # 5
    "Ground",     # 6
    "Building",   # 7
]

CLASS_NAMES_VI: List[str] = [
    "Khác (Đen)",
    "Trời & Mây (Xanh trời)",
    "Nước / Biển / Hồ (Xanh biển)",
    "Núi / Đồi / Đá (Nâu xám)",
    "Cây / Rừng (Xanh lá đậm)",
    "Cỏ / Đồng cỏ (Xanh lá tươi)",
    "Đất / Cát / Đường / Tuyết (Vàng cát)",
    "Công trình / Nhà / Cầu (Đỏ gạch)",
]

# Fixed 8-color RGB palette (uint8) used consistently for training visualization & Gradio canvas
PALETTE_RGB: np.ndarray = np.array(
    [
        [32, 32, 32],     # 0: Other (#202020)
        [135, 206, 235],  # 1: Sky (#87CEEB)
        [30, 144, 255],   # 2: Water (#1E90FF)
        [139, 125, 107],  # 3: Mountain (#8B7D6B)
        [34, 139, 34],    # 4: Tree (#228B22)
        [124, 252, 0],    # 5: Grass (#7CFC00)
        [222, 184, 135],  # 6: Ground (#DEB887)
        [205, 92, 92],    # 7: Building (#CD5C5C)
    ],
    dtype=np.uint8,
)

PALETTE_HEX: List[str] = [
    "#202020",
    "#87CEEB",
    "#1E90FF",
    "#8B7D6B",
    "#228B22",
    "#7CFC00",
    "#DEB887",
    "#CD5C5C",
]

# Mapping from ADE20K 0-indexed 150-class IDs (SegFormer ADE20K) to our 8 landscape classes
# Reference: ADE20K standard 150 labels
_ADE20K_GROUPS: Dict[int, List[int]] = {
    1: [2],                                         # sky
    2: [21, 26, 60, 109, 113, 128],                 # water, sea, river, swimming pool, waterfall, lake
    3: [16, 34, 68],                                # mountain, rock, hill
    4: [4, 72],                                     # tree, palm
    5: [9, 17, 29, 66],                             # grass, plant, field, flower
    6: [3, 6, 11, 13, 46, 52, 91, 94],              # floor, road, sidewalk, earth, sand, path, dirt track, land
    7: [0, 1, 25, 48, 61, 79, 84, 104],             # wall, building, house, skyscraper, bridge, hovel, tower, fountain
}

ADE20K_TO_8: np.ndarray = np.zeros(150, dtype=np.uint8)
for _cls_id, _ade_ids in _ADE20K_GROUPS.items():
    for _aid in _ade_ids:
        if 0 <= _aid < 150:
            ADE20K_TO_8[_aid] = _cls_id


def map_ade20k_to_8(ade_mask: np.ndarray) -> np.ndarray:
    """Map an ADE20K label array (0..149) to our 8 landscape class IDs (0..7)."""
    clipped = np.clip(ade_mask, 0, 149)
    return ADE20K_TO_8[clipped]


def mask_id_to_rgb(mask_id: np.ndarray) -> np.ndarray:
    """Convert an (H, W) uint8 class-ID mask (0..7) to an (H, W, 3) uint8 RGB image."""
    clipped = np.clip(mask_id.astype(np.int64), 0, NUM_CLASSES - 1)
    return PALETTE_RGB[clipped]


def rgb_to_mask_id(rgb: np.ndarray) -> np.ndarray:
    """Quantize an (H, W, 3) uint8 RGB canvas drawing to nearest 8-class IDs (0..7)."""
    rgb_f = rgb.astype(np.float32)  # (H, W, 3)
    pal_f = PALETTE_RGB.astype(np.float32)  # (8, 3)
    # Squared Euclidean distance in RGB space
    diff = rgb_f[:, :, None, :] - pal_f[None, None, :, :]  # (H, W, 8, 3)
    dist2 = np.sum(diff * diff, axis=-1)  # (H, W, 8)
    return np.argmin(dist2, axis=-1).astype(np.uint8)


def mask_id_to_onehot(mask_id: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Convert (H, W) or (B, H, W) long tensor to float one-hot (C, H, W) or (B, C, H, W)."""
    if mask_id.ndim == 2:
        oh = F.one_hot(mask_id.long().clamp(0, num_classes - 1), num_classes=num_classes)
        return oh.permute(2, 0, 1).float()
    if mask_id.ndim == 3:
        oh = F.one_hot(mask_id.long().clamp(0, num_classes - 1), num_classes=num_classes)
        return oh.permute(0, 3, 1, 2).float()
    raise ValueError(f"Expected 2D or 3D mask tensor, got shape {tuple(mask_id.shape)}")


def onehot_to_rgb_tensor(onehot: torch.Tensor) -> torch.Tensor:
    """Convert (B, 8, H, W) one-hot mask tensor to [-1, 1] RGB tensor for visualization grids."""
    ids = onehot.argmax(dim=1).cpu().numpy()  # (B, H, W)
    rgbs = np.stack([mask_id_to_rgb(m) for m in ids], axis=0)  # (B, H, W, 3) uint8
    t = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return t


def build_preset_masks(image_size: int = 256) -> Dict[str, Image.Image]:
    """Generate 6 clean procedural 8-color semantic landscape presets for Gradio demo."""
    s = image_size
    presets: Dict[str, np.ndarray] = {}

    # 1. Ocean & Sky
    m = np.full((s, s), 1, dtype=np.uint8)
    m[int(s * 0.55) :, :] = 2
    m[int(s * 0.85) :, :] = 6
    presets["Biển & Bờ cát"] = m

    # 2. Mountain & Lake
    m = np.full((s, s), 1, dtype=np.uint8)
    xs = np.linspace(0, 1, s)
    ridge = (s * (0.48 - 0.16 * np.sin(xs * np.pi) - 0.06 * np.sin(xs * 3 * np.pi))).astype(int)
    for x in range(s):
        m[ridge[x] : int(s * 0.65), x] = 3
    m[int(s * 0.65) :, :] = 2
    m[int(s * 0.62) : int(s * 0.72), : int(s * 0.25)] = 4
    m[int(s * 0.62) : int(s * 0.72), int(s * 0.75) :] = 4
    presets["Núi & Hồ nước"] = m

    # 3. Forest & Meadow
    m = np.full((s, s), 1, dtype=np.uint8)
    m[int(s * 0.35) : int(s * 0.62), :] = 4
    m[int(s * 0.62) :, :] = 5
    presets["Rừng cây & Đồng cỏ"] = m

    # 4. Mountain Valley & Road
    m = np.full((s, s), 1, dtype=np.uint8)
    for x in range(s):
        h = int(s * (0.35 + 0.18 * abs(x / s - 0.5)))
        m[h : int(s * 0.62), x] = 3
    m[int(s * 0.62) :, :] = 5
    for y in range(int(s * 0.62), s):
        prog = (y - int(s * 0.62)) / max(s - int(s * 0.62), 1)
        half_w = int(s * (0.03 + 0.14 * prog))
        cx = s // 2
        m[y, max(0, cx - half_w) : min(s, cx + half_w)] = 6
    presets["Thung lũng & Con đường"] = m

    # 5. Lakeside Village
    m = np.full((s, s), 1, dtype=np.uint8)
    m[int(s * 0.40) : int(s * 0.58), :] = 3
    m[int(s * 0.52) : int(s * 0.68), : int(s * 0.45)] = 4
    m[int(s * 0.48) : int(s * 0.66), int(s * 0.52) : int(s * 0.80)] = 7
    m[int(s * 0.66) :, :] = 2
    presets["Làng ven hồ"] = m

    # 6. Desert Dunes
    m = np.full((s, s), 1, dtype=np.uint8)
    for x in range(s):
        dune = int(s * (0.50 + 0.08 * np.sin(x / s * 2 * np.pi)))
        m[dune:, x] = 6
    presets["Cồn cát & Bầu trời"] = m

    return {name: Image.fromarray(mask_id_to_rgb(arr)) for name, arr in presets.items()}
