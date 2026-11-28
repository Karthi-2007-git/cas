"""Image transforms for subject-robust training.

Cells in C-NMC are rotation-invariant, centred on a black background and vary
mostly in stain between subjects and acquisition days.  The training
transform therefore uses full rotations, both flips, a mild crop and a
haematoxylin-eosin-DAB (HED) stain jitter, which perturbs exactly the colour
statistics that differ between patients.
"""
from __future__ import annotations

import torch
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ruifrok & Johnston stain vectors (rows: haematoxylin, eosin, DAB).
_RGB_FROM_HED = torch.tensor(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=torch.float32
)
_HED_FROM_RGB = torch.linalg.inv(_RGB_FROM_HED)


class HEDJitter:
    """Randomly scale and shift each stain channel in optical-density space."""

    def __init__(self, sigma: float = 0.05, bias: float = 0.02, p: float = 0.8):
        self.sigma, self.bias, self.p = sigma, bias, p

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) > self.p:
            return image
        c, h, w = image.shape
        rgb = image.clamp(1e-6, 1.0).permute(1, 2, 0).reshape(-1, 3)
        od = -torch.log(rgb)
        hed = od @ _HED_FROM_RGB
        alpha = 1.0 + (torch.rand(3) * 2 - 1) * self.sigma
        beta = (torch.rand(3) * 2 - 1) * self.bias
        hed = hed * alpha + beta
        rgb = torch.exp(-(hed @ _RGB_FROM_HED)).clamp(0.0, 1.0)
        out = rgb.reshape(h, w, 3).permute(2, 0, 1)
        # Keep the black background black (C-NMC cells are pre-segmented).
        background = image.sum(0, keepdim=True) < 0.03
        return torch.where(background, image, out)


def train_transform(size: int = 224, stain_jitter: bool = True) -> transforms.Compose:
    steps = [
        transforms.Resize((size, size)),
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
    ]
    if stain_jitter:
        steps.append(HEDJitter())
    steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


def eval_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TwoViews:
    """Return two independent augmentations of one image (for SupCon)."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return torch.stack((self.transform(image), self.transform(image)))
