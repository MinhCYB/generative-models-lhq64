"""Paired (landscape image, 8-class semantic mask) Dataset and DataLoader utilities."""

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.semantic import NUM_CLASSES, mask_id_to_onehot

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class PairedLandscapeMaskDataset(Dataset):
    """Loads paired (RGB image in [-1, 1], 8-channel one-hot semantic mask) tensors."""

    def __init__(
        self,
        img_dir: str,
        mask_dir: str,
        image_size: int = 256,
        horizontal_flip: bool = False,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.horizontal_flip = horizontal_flip

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        img_paths = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.pairs: List[Tuple[Path, Path]] = []
        for p in img_paths:
            mp = self.mask_dir / f"{p.stem}.png"
            if mp.exists():
                self.pairs.append((p, mp))

        if not self.pairs:
            raise RuntimeError(f"No matched (image, mask) pairs found between {img_dir} and {mask_dir}")

        self.img_to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if im.size != (self.image_size, self.image_size):
                im = im.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        with Image.open(mask_path) as mk:
            mk = mk.convert("L")
            if mk.size != (self.image_size, self.image_size):
                mk = mk.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        if self.horizontal_flip and random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mk = mk.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        img_t = self.img_to_tensor(im)  # (3, H, W) in [-1, 1]
        mask_id = torch.from_numpy(np.array(mk, dtype=np.int64)).clamp(0, NUM_CLASSES - 1)  # (H, W)
        mask_oh = mask_id_to_onehot(mask_id, num_classes=NUM_CLASSES)  # (8, H, W)
        return img_t, mask_oh, mask_id


def create_cond_dataloader(
    img_dir: str,
    mask_dir: str,
    image_size: int = 256,
    batch_size: int = 32,
    shuffle: bool = True,
    horizontal_flip: bool = False,
    num_workers: int = 2,
    drop_last: Optional[bool] = None,
) -> DataLoader:
    dataset = PairedLandscapeMaskDataset(
        img_dir=img_dir,
        mask_dir=mask_dir,
        image_size=image_size,
        horizontal_flip=horizontal_flip,
    )
    if drop_last is None:
        drop_last = shuffle
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
