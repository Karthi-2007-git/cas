import numpy as np
import pandas as pd
import pytest

from scripts.make_split import make_split
from src.data import load_records
from src.evaluate import select_threshold


def test_threshold_is_selected_from_validation_predictions():
    threshold = select_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert 0.05 <= threshold <= 0.95


def test_subject_labels_must_be_consistent(tmp_path):
    from PIL import Image

    image = tmp_path / "cell.png"
    Image.new("RGB", (4, 4)).save(image)
    records = pd.DataFrame(
        [
            {"image": str(image), "label": 0, "subject_id": "patient-1"},
            {"image": str(image), "label": 1, "subject_id": "patient-1"},
        ]
    )
    csv_path = tmp_path / "labels.csv"
    records.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="inconsistent"):
        load_records(csv_path)


def test_make_split_keeps_subjects_in_one_split():
    frame = pd.DataFrame(
        [
            {"image": f"cell-{subject}-{index}.png", "label": label, "subject_id": subject}
            for subject, label in [("a", 0), ("b", 0), ("c", 1), ("d", 1)]
            for index in range(2)
        ]
    )
    result = make_split(frame, val_size=0.25, test_size=0.25, seed=3)
    assignments = result.groupby("subject_id")["split"].nunique()
    assert np.all(assignments.to_numpy() == 1)
