"""Inference-only evaluation of previously trained single-split checkpoints on the NVIDIA GPU.

No training. Each checkpoint was trained by src/train.py on the CSV's own split
column (train / val / test), so it is scored on that same held-out test split;
cross-validation folds would put its training patients into test and leak.
Threshold selection (validation patients) and every metric reuse the functions
from src/train_cv.py, so the outputs have the same format as a CV fold:
metrics.json, predictions.csv, embeddings.npz, subjects.json.

    python scripts/infer_checkpoints.py --csv data/cnmc/split.csv --image-root data/cnmc \
        --output runs/inference
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment import eval_transform  # noqa: E402
from src.data import load_records  # noqa: E402
from src.embedding_metrics import differentiation_report  # noqa: E402
from src.evaluate import select_threshold  # noqa: E402
from src.metrics import (binary_metrics, expected_calibration_error, patient_level_metrics,  # noqa: E402
                         subject_bootstrap_metrics)
from src.models import DinoClassifier, ResNetClassifier  # noqa: E402
from src.train_cv import CellSubjectDataset, fixed_split, predict, resolve_device  # noqa: E402

# Checkpoints evaluated on the shared fixed test split (same_test_split in rank_checkpoints.py).
CHECKPOINTS = {
    "resnet50": ("ResNet-50 (fine-tuned)", lambda: ResNetClassifier()),
    "dinov3-attention-finetuned": ("DINOv3-S/16 + attention (fine-tuned)",
                                   lambda: DinoClassifier("facebook/dinov3-vits16-pretrain-lvd1689m", True)),
    "dinov3-attention-balanced": ("DINOv3-S/16 + attention (frozen, class-weighted)",
                                  lambda: DinoClassifier("facebook/dinov3-vits16-pretrain-lvd1689m", True)),
    "dinov2-attention": ("DINOv2-S/14 + attention (frozen)",
                         lambda: DinoClassifier("facebook/dinov2-small", True)),
}


def evaluate_checkpoint(name, build, runs, out_root, splits, subject_index, device, args):
    _, train_df, val_df, test_df = splits
    model = build()
    state = torch.load(runs / name / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    tf = eval_transform(224)
    loader = lambda df: DataLoader(CellSubjectDataset(df, subject_index, tf), args.batch_size,
                                   num_workers=args.workers, pin_memory=True)
    t0 = time.time()
    val = predict(model, loader(val_df), device)
    test = predict(model, loader(test_df), device, collect_embeddings=True)
    seconds = time.time() - t0

    threshold = select_threshold(val["labels"], val["probabilities"], None)
    inv = {v: k for k, v in subject_index.items()}
    val_subjects = [inv[i] for i in val["subjects"]]
    val_pat = (pd.DataFrame({"s": val_subjects, "y": val["labels"], "p": val["probabilities"]})
               .groupby("s").agg(y=("y", "first"), p=("p", "mean")))
    patient_threshold = select_threshold(val_pat["y"], val_pat["p"]) if val_pat["y"].nunique() == 2 else 0.5
    test_subjects = [inv[i] for i in test["subjects"]]

    # Same layout as a CV run (<config>/fold<k>-seed<s>/) so scripts/summarize_cv.py can read it;
    # here "fold0" is the fixed CSV split and "seed42" the evaluation (bootstrap) seed.
    run_dir = out_root / name / f"fold0-seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "image": test_df.reset_index(drop=True)["image"], "subject_id": test_subjects,
        "label": test["labels"], "probability": test["probabilities"], "fold": 0, "seed": args.seed,
        "threshold": threshold,
    }).to_csv(run_dir / "predictions.csv", index=False)
    np.savez_compressed(run_dir / "embeddings.npz", z=test["embeddings"].astype(np.float16),
                        labels=test["labels"], subjects=np.asarray(test_subjects))
    (run_dir / "subjects.json").write_text(json.dumps({
        "train": sorted(train_df["subject_id"].astype(str).unique().tolist()),
        "val": sorted(val_df["subject_id"].astype(str).unique().tolist()),
        "test": sorted(test_df["subject_id"].astype(str).unique().tolist()),
    }, indent=2))

    y, p = test["labels"].tolist(), test["probabilities"].tolist()
    metrics = {
        "run": name, "model": CHECKPOINTS[name][0], "checkpoint": f"runs/{name}/best.pt",
        "split": "fixed (CSV split column)", "fold": 0, "seed": args.seed, "threshold": threshold, "patient_threshold": patient_threshold,
        "n_test_cells": len(y), "n_test_subjects": int(len(set(test_subjects))),
        "cell": binary_metrics(y, p, threshold),
        "cell_at_0.5": binary_metrics(y, p, 0.5),
        "patient": patient_level_metrics(y, p, test_subjects, patient_threshold),
        "ece": expected_calibration_error(y, p),
        "validation": binary_metrics(val["labels"].tolist(), val["probabilities"].tolist(), threshold),
        "subject_bootstrap": subject_bootstrap_metrics(y, p, test_subjects, threshold, repetitions=1000, seed=args.seed),
        "differentiation": differentiation_report(test["embeddings"], y, test_subjects, seed=args.seed),
        "inference_seconds": seconds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps({"run": name, "test_auc": metrics["cell"]["roc_auc"],
                      "bacc": metrics["cell"]["balanced_accuracy"], "patient_auc": metrics["patient"]["roc_auc"],
                      "seconds": round(seconds, 1)}), flush=True)
    del model
    torch.cuda.empty_cache()
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image-root", default=".")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--output", default="runs/inference")
    ap.add_argument("--only", nargs="*", default=None, help="subset of checkpoint names")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if available, otherwise CPU) | cuda | cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    frame = load_records(args.csv, args.image_root)
    subject_index = {s: i for i, s in enumerate(sorted(frame["subject_id"].astype(str).unique()))}
    splits = next(fixed_split(frame))
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config.json").write_text(json.dumps({**vars(args), "torch": torch.__version__,
                                                      "cuda": torch.version.cuda, "python": platform.python_version()},
                                                     indent=2))
    names = args.only or list(CHECKPOINTS)
    for name in names:
        evaluate_checkpoint(name, CHECKPOINTS[name][1], Path(args.runs), out_root, splits, subject_index, device, args)


if __name__ == "__main__":
    main()
