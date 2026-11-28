"""Create an A-to-B qualitative full-smear localization demo video.

The right-hand panel uses the existing purple-stain candidate heuristic. The
boxes are exploratory candidate regions, not trained leukemia detections or
expert annotations.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.smear_visualization import purple_candidate_overlay


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
CANVAS = (1280, 720)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.contain(image.convert("RGB"), size, method=Image.Resampling.LANCZOS)


def panel(
    canvas: Image.Image,
    image: Image.Image,
    title: str,
    position: tuple[int, int],
    size: tuple[int, int],
    draw: ImageDraw.ImageDraw,
) -> None:
    x, y = position
    fitted = fit_image(image, size)
    left = x + (size[0] - fitted.width) // 2
    top = y + (size[1] - fitted.height) // 2
    draw.rectangle((x, y, x + size[0], y + size[1]), outline=(175, 175, 175), width=2)
    canvas.paste(fitted, (left, top))
    draw.text((x, y - 34), title, fill=(245, 245, 245), font=font(24))


def make_frame(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    visible_boxes: int,
    image_number: int,
    total_images: int,
    stage: str,
) -> Image.Image:
    frame = Image.new("RGB", CANVAS, (24, 27, 32))
    draw = ImageDraw.Draw(frame)
    draw.text(
        (40, 24),
        "Full-smear candidate localization demo",
        fill=(255, 255, 255),
        font=font(32),
    )
    draw.text(
        (40, 66),
        "Exploratory stain-based candidates; not a clinical diagnosis",
        fill=(255, 203, 92),
        font=font(20),
    )

    panel_size = (560, 500)
    left_position = (40, 150)
    right_position = (680, 150)
    panel(frame, image, "A  Input full-smear image", left_position, panel_size, draw)

    result = image.convert("RGB").copy()
    result_draw = ImageDraw.Draw(result)
    for box in boxes[:visible_boxes]:
        result_draw.rectangle(box, outline=(255, 35, 35), width=max(2, image.width // 350))
    panel(
        frame,
        result,
        f"B  Candidate bounds ({visible_boxes}/{len(boxes)})",
        right_position,
        panel_size,
        draw,
    )
    draw.text(
        (40, 680),
        f"Image {image_number}/{total_images}   {stage}",
        fill=(210, 215, 220),
        font=font(18),
    )
    return frame


def run_ffmpeg(frame_dir: Path, output: Path, fps: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is required to create an MP4 demo video") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/all_idb1_demo"),
        help="Directory containing full-smear images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research_outputs/full_smear_qualitative/demo.mp4"),
    )
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seconds-per-image", type=float, default=3.0)
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--max-area", type=int, default=20_000)
    parser.add_argument("--threshold", type=float, default=0.08)
    args = parser.parse_args()
    if args.fps < 1 or args.seconds_per_image <= 0:
        raise ValueError("fps must be positive and seconds-per-image must be greater than zero")

    image_paths = sorted(
        path
        for path in args.input_root.glob("*")
        if path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.endswith(("_output.png", "_overlay.png"))
    )
    if not image_paths:
        raise FileNotFoundError(f"No input images found in {args.input_root}")

    frames_per_image = max(1, round(args.fps * args.seconds_per_image))
    with tempfile.TemporaryDirectory(prefix="cas-demo-") as temporary:
        frame_dir = Path(temporary)
        frame_index = 0
        total = len(image_paths)
        for image_number, image_path in enumerate(image_paths, start=1):
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            _, boxes = purple_candidate_overlay(
                image,
                min_area=args.min_area,
                max_area=args.max_area,
                threshold=args.threshold,
            )
            for step in range(frames_per_image):
                progress = step / max(1, frames_per_image - 1)
                visible = min(len(boxes), round(progress * (len(boxes) + 1)))
                stage = "Scanning candidate regions..." if visible < len(boxes) else "Candidate regions highlighted"
                frame = make_frame(image, boxes, visible, image_number, total, stage)
                frame.save(frame_dir / f"frame_{frame_index:06d}.png")
                frame_index += 1
        run_ffmpeg(frame_dir, args.output, args.fps)
    print(f"Wrote {args.output} ({frame_index} frames, {len(image_paths)} images)")


if __name__ == "__main__":
    main()
