from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SEGMENTATION_COLUMNS = (
    "image",
    "image_id",
    "subject_id",
    "label",
    "split",
    "image_scope",
    "width",
    "height",
    "mask_path",
    "mask_status",
)


def load_records(csv_path: str | Path, image_root: str | Path = ".") -> pd.DataFrame:
    """Load and validate image records.

    Required columns are image and label. Subject-level splitting requires
    subject_id; deriving it from filenames is only a fallback for exploration.
    """
    frame = pd.read_csv(csv_path)
    required = {"image", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    frame = frame.copy()
    root = Path(image_root).expanduser().resolve()

    def resolve_image(value: object) -> str:
        raw = Path(str(value)).expanduser()
        candidates = [raw if raw.is_absolute() else root / raw]
        # Split files are sometimes generated in a different checkout.  Keep
        # the portable path below the images/ directory when relocating them.
        # Also handles POSIX paths written on Linux and read on Windows
        # ("/mnt/.../images/x.png" is not "absolute" there).
        if not candidates[0].is_file() and "images" in raw.parts:
            candidates.append(root / "images" / Path(*raw.parts[raw.parts.index("images") + 1 :]))
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())
        return str(candidates[-1].resolve())

    frame["image"] = frame["image"].map(resolve_image)
    frame["label"] = frame["label"].astype(int)
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("label must contain only binary values 0 and 1")
    missing_files = [path for path in frame["image"] if not Path(path).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} image paths do not exist; first: {missing_files[0]}"
        )
    if "subject_id" not in frame:
        warnings.warn(
            "No subject_id column found; deriving subjects from filename prefixes. "
            "Verify this against the official C-NMC metadata.",
            UserWarning,
            stacklevel=2,
        )
        frame["subject_id"] = frame["image"].map(
            lambda value: Path(value).stem.rsplit("_", 1)[0]
        )
    frame["subject_id"] = frame["subject_id"].astype(str)
    subject_label_counts = frame.groupby("subject_id")["label"].nunique()
    inconsistent_subjects = subject_label_counts[subject_label_counts > 1]
    if not inconsistent_subjects.empty:
        examples = ", ".join(inconsistent_subjects.index[:5])
        raise ValueError(
            "Each subject_id must have one binary label; inconsistent subjects: "
            f"{examples}"
        )
    return frame.reset_index(drop=True)


def records_from_class_dirs(root: str | Path) -> pd.DataFrame:
    """Build records from root/{benign,malignant} or root/{0,1}."""
    root = Path(root)
    aliases = {
        0: ("0", "benign", "normal", "hem"),
        1: ("1", "malignant", "leukemic", "all"),
    }
    rows: list[dict[str, object]] = []
    for label, names in aliases.items():
        directories = [
            directory
            for name in names
            for directory in (root / name, *root.glob(f"*/{name}"))
            if directory.is_dir()
        ]
        for image in sorted(
            p
            for directory in directories
            for p in directory.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ):
            stem_parts = image.stem.split("_")
            if len(stem_parts) >= 2 and stem_parts[0] == "UID":
                subject_id = "_".join(stem_parts[:2])
            else:
                subject_id = image.stem.rsplit("_", 1)[0]
            rows.append({
                "image": str(image.resolve()),
                "label": label,
                "subject_id": subject_id,
            })
    if not rows:
        raise FileNotFoundError(f"No class directories/images found below {root}")
    return pd.DataFrame(rows)


def segmentation_metadata(
    records: pd.DataFrame,
    image_scope: str = "unknown",
) -> pd.DataFrame:
    """Add an explicit, mask-agnostic schema for future segmentation data.

    This helper never derives or fabricates masks.  ``image_scope`` must be
    confirmed by the data provider (for example, ``full_field``); the current
    C-NMC cell crops should therefore be passed as ``cell_crop`` or left as
    ``unknown``.
    """
    allowed_scopes = {"full_field", "cell_crop", "unknown"}
    if image_scope not in allowed_scopes:
        raise ValueError(f"image_scope must be one of {sorted(allowed_scopes)}")
    required = {"image", "label", "subject_id"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Records are missing required columns: {sorted(missing)}")

    result = records.copy()
    result["image"] = result["image"].astype(str)
    result["image_id"] = result["image"].map(lambda value: Path(value).stem)
    result["subject_id"] = result["subject_id"].astype(str)
    result["image_scope"] = image_scope
    def image_size(value: str) -> tuple[int, int]:
        with Image.open(value) as image:
            return image.size

    sizes = result["image"].map(image_size)
    result["width"] = sizes.map(lambda size: size[0]).astype("Int64")
    result["height"] = sizes.map(lambda size: size[1]).astype("Int64")
    result["mask_path"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result["mask_status"] = "not_provided"
    return result[[column for column in SEGMENTATION_COLUMNS if column in result]]


class CellDataset(Dataset):
    def __init__(self, records: pd.DataFrame, transform=None):
        self.records = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records.iloc[index]
        with Image.open(row["image"]) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])
