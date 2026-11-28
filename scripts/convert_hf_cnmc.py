from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image
from datasets import load_dataset
from PIL import UnidentifiedImageError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dwb2023/cnmc-leukemia-2019")
    parser.add_argument("--output-root", default="data/cnmc")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=True,
        help="Stream records to avoid creating a multi-gigabyte Arrow cache.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    image_root = output_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.dataset, split=args.split, streaming=args.streaming)
    rows: list[dict[str, object]] = []
    skipped = 0

    for index, item in enumerate(dataset):
        class_name = str(item.get("class_label") or item.get("label")).lower()
        label = 1 if class_name in {"all", "cancer", "malignant", "leukemic"} else 0
        folder = "malignant" if label else "benign"
        output_dir = image_root / folder
        output_dir.mkdir(parents=True, exist_ok=True)
        subject_id = str(item["subject_id"])
        output_path = output_dir / f"{subject_id}_{index}.png"
        raw_image = item["image"]
        try:
            if isinstance(raw_image, dict):
                if raw_image.get("bytes") is not None:
                    image = Image.open(BytesIO(raw_image["bytes"]))
                elif raw_image.get("path"):
                    image = Image.open(raw_image["path"])
                else:
                    raise ValueError(f"Image record {index} has no bytes or path")
            else:
                image = raw_image
            image = image.convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            skipped += 1
            print(f"Skipping unreadable image {index}: {error}")
            continue
        image.save(output_path)
        rows.append({
            "image": str(output_path.relative_to(output_root)),
            "label": label,
            "subject_id": subject_id,
        })

    pd.DataFrame(rows).to_csv(output_root / "labels.csv", index=False)
    print(f"Wrote {len(rows)} images and {output_root / 'labels.csv'}; skipped {skipped}")


if __name__ == "__main__":
    main()
