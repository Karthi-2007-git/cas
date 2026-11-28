"""Generate presentation slide images from the checked-in full-smear demo data."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.smear_visualization import purple_candidate_overlay


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "all_idb1_demo"
OUTPUT = ROOT / "slides"
SIZE = (1600, 900)


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def slide(title: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", SIZE, "#172554")
    draw = ImageDraw.Draw(image)
    draw.text((90, 90), title, fill="white", font=font(54))
    draw.text((90, 170), subtitle, fill="#c7d2fe", font=font(28))
    return image


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    images = [SOURCE / name for name in ("ImDB1.jpg", "ImDB2.jpg", "imgC1.jpg", "imgC2.jpg")]

    first = slide("Blood smear candidate explorer", "A browser demo for visualizing candidate regions")
    draw = ImageDraw.Draw(first)
    draw.text((90, 270), "A simple A-to-B story for a project presentation", fill="white", font=font(36))
    for index, line in enumerate([
        "1. Upload or select full-smear images",
        "2. Highlight purple-stain candidate regions",
        "3. Compare candidate density across images",
    ]):
        draw.text((120, 370 + index * 65), line, fill="#c7d2fe", font=font(30))
    first.save(OUTPUT / "01_overview.png")

    second = slide("Input images", "Full-smear examples used for the qualitative demonstration")
    for index, path in enumerate(images):
        with Image.open(path) as source:
            thumb = ImageOps.contain(source.convert("RGB"), (650, 270))
        x, y = 90 + (index % 2) * 760, 250 + (index // 2) * 300
        second.paste(thumb, (x, y))
        ImageDraw.Draw(second).text((x, y + 275), path.name, fill="white", font=font(22))
    second.save(OUTPUT / "02_input_images.png")

    third = slide("A → B localization", "The same image with heuristic candidate bounds highlighted")
    for index, path in enumerate(images[:2]):
        with Image.open(path) as source:
            source = source.convert("RGB")
            overlay, boxes = purple_candidate_overlay(source)
        left = ImageOps.contain(source, (650, 270))
        right = ImageOps.contain(overlay, (650, 270))
        x, y = 90 + index * 760, 290
        third.paste(left, (x, y))
        third.paste(right, (x, y + 300))
        ImageDraw.Draw(third).text((x, y - 32), f"{path.name}: input", fill="white", font=font(22))
        ImageDraw.Draw(third).text((x, y + 270), f"{len(boxes)} candidate regions", fill="#fecaca", font=font(22))
    third.save(OUTPUT / "03_localization.png")

    fourth = slide("Interpretation and limitations", "How to explain the result clearly")
    draw = ImageDraw.Draw(fourth)
    lines = [
        "The red boxes show regions selected by a colour and shape heuristic.",
        "The density value normalizes candidate count by image area.",
        "A higher value means more heuristic candidates in this demonstration.",
        "The boxes are not confirmed blast cells or segmentation masks.",
        "Clinical use would require expert labels, external validation,",
        "calibration, and review by qualified medical professionals.",
    ]
    for index, line in enumerate(lines):
        draw.text((120, 280 + index * 75), line, fill="white" if index < 2 else "#fde68a", font=font(30))
    fourth.save(OUTPUT / "04_limitations.png")
    print(f"Wrote {len(list(OUTPUT.glob('*.png')))} slides to {OUTPUT}")


if __name__ == "__main__":
    main()
