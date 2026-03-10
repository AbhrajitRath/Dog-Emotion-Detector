import os
import json
from pathlib import Path
from typing import Tuple, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


# ── Image transforms ────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_transforms(split: str = "train") -> transforms.Compose:
    """Return augmentation pipeline for train / val / test."""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:  # val / test / inference
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def get_inference_transform() -> transforms.Compose:
    return get_transforms("val")


# ── Dataset ──────────────────────────────────────────────────────────────────

class DogEmotionDataset(Dataset):
    """
    Expects data root organised as:
        root/
          happy/   img1.jpg  img2.jpg ...
          sad/     ...
          angry/   ...
          relaxed/ ...
    """

    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.classes, self.class_to_idx = self._find_classes()
        self.samples: List[Tuple[Path, int]] = self._make_dataset()

    def _find_classes(self) -> Tuple[List[str], Dict[str, int]]:
        classes = sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        if not classes:
            raise FileNotFoundError(f"No class folders found in {self.root}")
        return classes, {c: i for i, c in enumerate(classes)}

    def _make_dataset(self) -> List[Tuple[Path, int]]:
        samples = []
        for cls in self.classes:
            cls_dir = self.root / cls
            for fpath in cls_dir.iterdir():
                if fpath.suffix.lower() in self.VALID_EXTS:
                    samples.append((fpath, self.class_to_idx[cls]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── DataLoader helpers ────────────────────────────────────────────────────────

def build_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    val_split: float = 0.15,
    test_split: float = 0.10,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int], List[str]]:
    """Split dataset into train/val/test and return DataLoaders."""
    import random
    from torch.utils.data import Subset

    full_dataset = DogEmotionDataset(data_dir, transform=None)
    n = len(full_dataset)
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    n_test = int(n * test_split)
    n_val  = int(n * val_split)
    test_idx  = indices[:n_test]
    val_idx   = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    train_ds = Subset(DogEmotionDataset(data_dir, transform=get_transforms("train")), train_idx)
    val_ds   = Subset(DogEmotionDataset(data_dir, transform=get_transforms("val")),   val_idx)
    test_ds  = Subset(DogEmotionDataset(data_dir, transform=get_transforms("val")),   test_idx)

    # Weighted sampler to handle class imbalance
    labels = [full_dataset.samples[i][1] for i in train_idx]
    class_counts = torch.bincount(torch.tensor(labels))
    weights = 1.0 / class_counts.float()
    sample_weights = weights[torch.tensor(labels)]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, full_dataset.class_to_idx, full_dataset.classes


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  ✔ Checkpoint saved → {path}")


def save_class_map(class_to_idx: Dict[str, int], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(class_to_idx, f, indent=2)
    print(f"  ✔ Class map saved  → {path}")
