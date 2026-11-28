"""Prepare ALL-IDB1 full-field images and blast-centroid annotations.

ALL-IDB1's official annotations are blast centroids, not pixel masks.  This
script can render explicit Gaussian point targets for weakly supervised
localization; those targets must not be reported as expert pixel masks.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


def read_xyc(path: Path) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for line in path.read_text().splitlines():
        fields = line.replace(",", " ").split()
        if len(fields) < 2:
            continue
        try:
            points.append((float(fields[0]), float(fields[1])))
        except ValueError:
            continue
    return points


def render_point_target(size: tuple[int, int], points: list[tuple[float, float]], radius: int) -> Image.Image:
    target = Image.new("L", size, 0)
    draw = ImageDraw.Draw(target)
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, help="Directory containing ALL-IDB images and .xyc files.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--radius", type=int, default=12)
    args = parser.parse_args()
    if args.radius < 1:
        raise ValueError("--radius must be positive")
    source = Path(args.input_root).expanduser().resolve()
    output = Path(args.output_root).expanduser().resolve()
    image_paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    if not image_paths:
        raise FileNotFoundError(f"No full-field image files found below {source}")
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for image_path in image_paths:
        annotation = image_path.with_suffix(".xyc")
        if not annotation.exists():
            continue
        with Image.open(image_path) as image:
            size = image.size
            target = render_point_target(size, read_xyc(annotation), args.radius)
            relative = image_path.relative_to(source)
            target_path = output / "targets" / relative.with_suffix(".png")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target.save(target_path)
        rows.append({
            "image": str(image_path),
            "target": str(target_path),
            "image_id": image_path.stem,
            "blast_points": len(read_xyc(annotation)),
            "target_type": "centroid_disk_weak_target",
            "width": size[0],
            "height": size[1],
        })
    if not rows:
        raise ValueError("No image/.xyc pairs found; obtain ALL-IDB1 access and extract both files.")
    with (output / "metadata.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} image/annotation pairs in {output}")
    print("Targets are centroid-derived weak targets, not expert pixel masks.")


if __name__ == "__main__":
    main()
