from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_records, segmentation_metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create mask-agnostic metadata for a segmentation data request."
    )
    parser.add_argument("--csv", required=True, help="Existing image metadata CSV.")
    parser.add_argument("--image-root", default=".", help="Root used to resolve image paths.")
    parser.add_argument("--output", required=True, help="Output metadata CSV.")
    parser.add_argument(
        "--image-scope",
        choices=("full_field", "cell_crop", "unknown"),
        default="unknown",
        help="Provider-confirmed scope; this does not inspect or create masks.",
    )
    args = parser.parse_args()

    records = load_records(args.csv, args.image_root)
    metadata = segmentation_metadata(records, args.image_scope)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output, index=False)
    print(f"Wrote {len(metadata)} records to {output}")
    print(metadata["mask_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
