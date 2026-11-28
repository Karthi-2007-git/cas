from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_records


def make_split(frame: pd.DataFrame, val_size: float, test_size: float, seed: int) -> pd.DataFrame:
    label_counts = frame.groupby("subject_id")["label"].nunique()
    inconsistent = label_counts[label_counts > 1]
    if not inconsistent.empty:
        examples = ", ".join(inconsistent.index[:5])
        raise ValueError(
            "Cannot split subjects with multiple labels; inconsistent subjects: "
            f"{examples}"
        )
    subjects = frame[["subject_id", "label"]].drop_duplicates("subject_id")
    train_subjects, held_subjects = train_test_split(
        subjects,
        test_size=val_size + test_size,
        random_state=seed,
        stratify=subjects["label"] if subjects["label"].value_counts().min() >= 2 else None,
    )
    relative_test = test_size / (val_size + test_size)
    val_subjects, test_subjects = train_test_split(
        held_subjects,
        test_size=relative_test,
        random_state=seed,
        stratify=held_subjects["label"] if held_subjects["label"].value_counts().min() >= 2 else None,
    )
    assignments = pd.concat(
        [
            train_subjects.assign(split="train"),
            val_subjects.assign(split="val"),
            test_subjects.assign(split="test"),
        ]
    )[["subject_id", "split"]]
    result = frame.drop(columns=["split"], errors="ignore").merge(assignments, on="subject_id", validate="many_to_one")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.val_size <= 0 or args.test_size <= 0 or args.val_size + args.test_size >= 1:
        raise ValueError("val-size and test-size must be positive and sum to less than 1")
    frame = make_split(load_records(args.csv, args.image_root), args.val_size, args.test_size, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(frame.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
