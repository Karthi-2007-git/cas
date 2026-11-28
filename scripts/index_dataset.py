from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import records_from_class_dirs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create image/label/subject_id metadata from class directories."
    )
    parser.add_argument(
        "--root",
        required=True,
        help="Directory containing benign/normal and malignant/leukemic folders.",
    )
    parser.add_argument("--output", required=True, help="Output CSV path.")
    args = parser.parse_args()

    records = records_from_class_dirs(args.root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output, index=False)
    print(f"Wrote {len(records)} records to {output}")
    print(records.groupby(["label"]).size().to_string())


if __name__ == "__main__":
    main()
