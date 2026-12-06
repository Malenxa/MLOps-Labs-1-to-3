"""Dataset loading and splitting utilities for Oxford-IIIT Pet."""

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

DEFAULT_DATA_DIR = Path("data")
DEFAULT_IMAGE_SIZE = (224, 224)


def get_base_transform(image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Resize images to target size and scale pixel values to [0, 1] as tensors."""
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize(image_size),
            transforms.ToTensor(),
        ]
    )


def get_datasets(
    data_dir: Path = DEFAULT_DATA_DIR,
    val_ratio: float = 0.2,
    seed: int = 42,
    download: bool = True,
) -> tuple[Dataset, Dataset, Dataset, list[str]]:
    """Load Oxford-IIIT Pet trainval (split into train/val) and test datasets."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1 (exclusive)")

    transform = get_base_transform()

    full_trainval = OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        target_types="category",
        transform=transform,
        download=download,
    )
    test_dataset = OxfordIIITPet(
        root=str(data_dir),
        split="test",
        target_types="category",
        transform=transform,
        download=download,
    )

    total_len = len(full_trainval)
    val_len = int(total_len * val_ratio)
    train_len = total_len - val_len

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_trainval,
        lengths=[train_len, val_len],
        generator=generator,
    )

    class_names = list(full_trainval.classes)
    return train_dataset, val_dataset, test_dataset, class_names


def get_dataloaders(
    batch_size: int = 32,
    data_dir: Path = DEFAULT_DATA_DIR,
    val_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Create reproducible DataLoaders for train, validation, and test splits."""
    train_ds, val_ds, test_ds, class_names = get_datasets(
        data_dir=data_dir,
        val_ratio=val_ratio,
        seed=seed,
    )

    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, class_names