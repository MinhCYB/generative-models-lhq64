"""Dataset and DataLoader utilities for standardized 64x64 LHQ landscape images."""

from pathlib import Path
from typing import List, Optional

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class LandscapeFolderDataset(Dataset):
    """Loads landscape images from a directory and normalizes them to [-1, 1]."""

    def __init__(
        self,
        root_dir: str,
        image_size: int = 64,
        horizontal_flip: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        self.image_paths: List[Path] = sorted(
            p for p in self.root_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise RuntimeError(f"No images found in {self.root_dir}")

        tfms = [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ]
        if horizontal_flip:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        tfms.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self.transform = transforms.Compose(tfms)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img)


def create_dataloader(
    root_dir: str,
    image_size: int = 64,
    batch_size: int = 64,
    shuffle: bool = True,
    horizontal_flip: bool = False,
    num_workers: int = 2,
    drop_last: Optional[bool] = None,
) -> DataLoader:
    """Create a standardized PyTorch DataLoader."""
    dataset = LandscapeFolderDataset(
        root_dir=root_dir,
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
