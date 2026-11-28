"""DINOv3 patch-feature segmentation models.

This module only defines a trainable decoder path.  It does not infer or
manufacture annotation masks: callers must provide real masks for training
and evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .models import _encoder_output, _extract_features


class DinoV3SegmentationDecoder(nn.Module):
    """Decode DINOv3 patch tokens into a dense segmentation logit map.

    DINOv3 ViT-S/16 produces one token per 16x16 patch (384 channels for the
    released small model).  The decoder keeps the patch grid intact, mixes
    neighbouring patches with convolutions, and resizes only at the end.  The
    final resize makes it suitable for full-field images of arbitrary size;
    inputs should preferably be padded/resized to dimensions divisible by 16.
    """

    def __init__(
        self,
        feature_dim: int = 384,
        num_classes: int = 1,
        decoder_dim: int = 192,
        blocks: int = 3,
    ):
        super().__init__()
        if min(feature_dim, num_classes, decoder_dim, blocks) < 1:
            raise ValueError("feature_dim, num_classes, decoder_dim, and blocks must be positive")
        self.projection = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, decoder_dim),
        )
        self.blocks = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1),
                    nn.GroupNorm(math.gcd(32, decoder_dim), decoder_dim),
                    nn.GELU(),
                )
                for _ in range(blocks)
            ]
        )
        self.head = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        grid_size: tuple[int, int],
        output_size: Sequence[int],
    ) -> torch.Tensor:
        """Return logits shaped ``(batch, num_classes, output_height, width)``."""
        if patch_tokens.ndim != 3:
            raise ValueError("patch_tokens must have shape (batch, patches, channels)")
        height, width = (int(grid_size[0]), int(grid_size[1]))
        if height < 1 or width < 1 or height * width != patch_tokens.shape[1]:
            raise ValueError("grid_size does not match the number of patch tokens")
        if len(output_size) != 2 or min(int(output_size[0]), int(output_size[1])) < 1:
            raise ValueError("output_size must contain two positive dimensions")
        features = self.projection(patch_tokens)
        features = features.transpose(1, 2).reshape(patch_tokens.shape[0], -1, height, width)
        features = self.blocks(features)
        logits = self.head(features)
        return F.interpolate(logits, size=tuple(map(int, output_size)), mode="bilinear", align_corners=False)


class DinoV3ViTS16Segmenter(nn.Module):
    """Attach :class:`DinoV3SegmentationDecoder` to a DINOv3 ViT-S/16 encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        feature_dim: int = 384,
        num_classes: int = 1,
        patch_size: int = 16,
        freeze_backbone: bool = True,
        decoder_dim: int = 192,
    ):
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.encoder = encoder
        self.patch_size = patch_size
        self.decoder = DinoV3SegmentationDecoder(
            feature_dim=feature_dim,
            num_classes=num_classes,
            decoder_dim=decoder_dim,
        )
        if freeze_backbone:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape (batch, channels, height, width)")
        output = _encoder_output(self.encoder, images)
        _, patch_tokens = _extract_features(output)
        if patch_tokens is None:
            raise RuntimeError("DINOv3 encoder output does not contain patch tokens")
        grid_size = _patch_grid(patch_tokens.shape[1], images.shape[-2:], self.patch_size)
        return self.decoder(patch_tokens, grid_size, images.shape[-2:])


def _patch_grid(
    token_count: int, image_size: Sequence[int], patch_size: int
) -> tuple[int, int]:
    """Infer the patch grid, rejecting silent token/image shape mismatches."""
    image_height, image_width = map(int, image_size)
    expected = (image_height // patch_size, image_width // patch_size)
    if expected[0] > 0 and expected[1] > 0 and math.prod(expected) == token_count:
        return expected
    side = math.isqrt(token_count)
    if side * side == token_count:
        return side, side
    raise ValueError(
        f"cannot infer patch grid for {token_count} tokens and image size "
        f"{tuple(image_size)}; use dimensions divisible by patch_size"
    )
