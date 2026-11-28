"""Create reproducible paper-supporting outputs without overstating evidence."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.smear_visualization import purple_candidate_overlay


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "data" / "all_idb1_demo"
    output = root / "research_outputs" / "full_smear_qualitative"
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for image_path in sorted(source.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            continue
        if image_path.name.endswith("_output.png") or image_path.name.endswith("_overlay.png"):
            continue
        image = Image.open(image_path).convert("RGB")
        overlay, boxes = purple_candidate_overlay(image)
        overlay_path = output / f"{image_path.stem}_candidate_overlay.png"
        overlay.save(overlay_path)
        rows.append(
            {
                "image": str(image_path.relative_to(root)),
                "overlay": str(overlay_path.relative_to(root)),
                "width": image.width,
                "height": image.height,
                "candidate_boxes": len(boxes),
                "annotation_status": "none_available",
                "evaluation_status": "qualitative_only",
            }
        )
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metrics = json.loads(
        (root / "runs" / "hybrid-resnet-diffusion-raw-15epochs" / "history.json").read_text()
    )
    report = {
        "full_smear_images_processed": len(rows),
        "full_smear_ground_truth_masks": 0,
        "full_smear_accuracy": None,
        "cropped_cell_test_metrics": metrics["test"],
        "interpretation": (
            "Qualitative overlays are stain-based candidates, not trained cancer "
            "detections. Full-smear accuracy is unavailable because these official "
            "illustrations have no labels or blast-coordinate annotations."
        ),
    }
    (output / "research_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
