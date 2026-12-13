from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import BATCH_SIZE, IMAGE_SIZE, TEST_DIR, TRAIN_DIR


def get_train_transform(image_size: int = IMAGE_SIZE):
    """Build training spectrogram transform with clamped Gaussian noise."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Lambda(
            lambda x: torch.clamp(x + 0.02 * torch.randn_like(x), 0.0, 1.0)
        ),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_test_transform(image_size: int = IMAGE_SIZE):
    """Build deterministic evaluation/inference spectrogram transform."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def build_dataloaders(
    train_dir: str = TRAIN_DIR,
    test_dir: str = TEST_DIR,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
):
    """Construct train/test ImageFolder datasets and DataLoaders on demand."""
    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=get_train_transform(image_size=image_size),
    )
    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=get_test_transform(image_size=image_size),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_dataset, test_dataset, train_loader, test_loader


if __name__ == "__main__":
    train_ds, test_ds, _, _ = build_dataloaders()
    print(train_ds.class_to_idx)
    print("Train:", len(train_ds))
    print("Test:", len(test_ds))
