"""Prototype full-smear candidate visualization.

This is a stain/color heuristic for visual inspection only. It is not a
trained cancer detector and must not be evaluated as a SAM2 segmentation
model or used as ground truth.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def purple_candidate_overlay(
    image: Image.Image,
    *,
    min_area: int = 20,
    max_area: int = 20_000,
    threshold: float = 0.08,
) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Draw heuristic purple-stain candidate boxes and boundaries."""
    if min_area < 1 or max_area < min_area:
        raise ValueError("area bounds are invalid")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (blue > red + threshold) & (blue > green + threshold) & (red > green * 0.75)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
    labels, count = ndimage.label(mask)
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    boxes: list[tuple[int, int, int, int]] = []
    for component in range(1, count + 1):
        ys, xs = np.where(labels == component)
        area = len(xs)
        if not min_area <= area <= max_area:
            continue
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        boxes.append(box)
        component_mask = labels == component
        boundary = component_mask & ~ndimage.binary_erosion(
            component_mask, structure=np.ones((3, 3))
        )
        by, bx = np.where(boundary)
        draw.point(list(zip(bx.tolist(), by.tolist())), fill=(255, 255, 0))
        draw.rectangle(box, outline=(255, 0, 0), width=2)
    return overlay, boxes
