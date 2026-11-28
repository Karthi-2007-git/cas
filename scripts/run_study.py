"""Cross-platform (Windows/Linux) driver for the full CAS study on an NVIDIA GPU.

    python scripts/run_study.py --stage all          # compact, resnet, dinov3, summaries
    python scripts/run_study.py --stage compact      # only the compact-encoder study
    python scripts/run_study.py --stage summarize    # rebuild tables/figures from runs/

Every stage skips folds that already have metrics.json, so it can be resumed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CSV, IMG = "data/cnmc/split.csv", "data/cnmc"
DINO = "facebook/dinov3-vits16-pretrain-lvd1689m"


def run(args: list[str]) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, "-m", "src.train_cv", *args], cwd=ROOT, check=True)


def compact(device: str, seeds: list[str]) -> None:
    base = ["--device", device, "--csv", CSV, "--image-root", IMG, "--model", "cas", "--model-name", "compactcnn",
            "--trainable-blocks", "-1", "--folds", "5", "--seeds", *seeds, "--epochs", "30", "--patience", "8",
            "--image-size", "64", "--lr-head", "1e-3", "--lr-backbone", "1e-3", "--weight-decay", "5e-4",
            "--workers", "4", "--amp", "--eval-batch-size", "512"]
    for name, loss, fusion in [("ce-cls", "ce", "cls"), ("ce-alpha", "ce", "alpha"), ("supcon-alpha", "ce+supcon", "alpha"),
                               ("xsupcon-cls", "ce+xsupcon", "cls"), ("xsupcon-alpha", "ce+xsupcon", "alpha")]:
        run(base + ["--loss", loss, "--fusion", fusion, "--output-dir", f"runs/gpu/compact/{name}"])


def pretrained(device: str, seeds: list[str], encoder: str) -> None:
    if encoder == "resnet":
        enc, blocks, bs = ["--model-name", "resnet50"], "2", []
    else:
        enc, blocks, bs = ["--model-name", DINO], "4", []
    base = ["--device", device, "--csv", CSV, "--image-root", IMG, "--model", "cas", *enc, "--trainable-blocks", blocks,
            "--folds", "5", "--seeds", *seeds, "--epochs", "15", "--patience", "5", "--image-size", "224",
            "--workers", "4", "--amp", *bs]
    for name, loss, fusion in [("ce-cls", "ce", "cls"), ("supcon-alpha", "ce+supcon", "alpha"), ("xsupcon-alpha", "ce+xsupcon", "alpha")]:
        run(base + ["--loss", loss, "--fusion", fusion, "--output-dir", f"runs/gpu/{encoder}/{name}"])


def summarize() -> None:
    for group in ("compact", "resnet", "dinov3"):
        d = ROOT / "runs" / "gpu" / group
        if d.exists():
            subprocess.run([PY, "scripts/summarize_cv.py", "--runs", str(d), "--proposed", "xsupcon-alpha",
                            "--output", f"research_outputs/gpu_study/{group}"], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "compact", "resnet", "dinov3", "summarize"], default="all")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if available, otherwise CPU) | cuda | cpu")
    ap.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    a = ap.parse_args()
    if a.stage in ("all", "compact"):
        compact(a.device, a.seeds)
    if a.stage in ("all", "resnet"):
        pretrained(a.device, a.seeds, "resnet")
    if a.stage in ("all", "dinov3"):
        pretrained(a.device, a.seeds, "dinov3")
    summarize()


if __name__ == "__main__":
    main()
