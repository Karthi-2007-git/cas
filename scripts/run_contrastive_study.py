"""Cross-platform replacement for run_contrastive_study.sh.

Examples:
    python scripts/run_contrastive_study.py --seeds 42 --device auto
    python scripts/run_contrastive_study.py --stage compact --device cpu
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = "data/cnmc/split.csv"
IMAGE_ROOT = "data/cnmc"
ENCODER = "facebook/dinov3-vits16-pretrain-lvd1689m"


def run(arguments: list[str]) -> None:
    command = [sys.executable, "-m", "src.train_cv", *arguments]
    print(">>", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def common(args: argparse.Namespace) -> list[str]:
    result = [
        "--csv", args.csv, "--image-root", args.image_root, "--folds", str(args.folds),
        "--seeds", *map(str, args.seeds), "--epochs", str(args.epochs),
        "--patience", str(args.patience), "--workers", str(args.workers),
        "--device", args.device,
    ]
    if args.amp:
        result.append("--amp")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "compact", "resnet", "dinov3"), default="all")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--csv", default=CSV)
    parser.add_argument("--image-root", default=IMAGE_ROOT)
    args = parser.parse_args()

    base = common(args)
    stages = []
    if args.stage in {"all", "compact"}:
        stages.append((
            "compact",
            ["--model", "cas", "--model-name", "compactcnn", "--trainable-blocks", "-1",
             "--image-size", "64", "--lr-head", "1e-3", "--lr-backbone", "1e-3",
             "--weight-decay", "5e-4", "--eval-batch-size", "512"],
            [("ce-cls", "ce", "cls"), ("ce-alpha", "ce", "alpha"),
             ("supcon-alpha", "ce+supcon", "alpha"), ("xsupcon-cls", "ce+xsupcon", "cls"),
             ("xsupcon-alpha", "ce+xsupcon", "alpha")],
        ))
    if args.stage in {"all", "resnet", "dinov3"}:
        for name, model_name, blocks, output in (
            ("resnet", "resnet50", 2, "runs/gpu/resnet"),
            ("dinov3", ENCODER, 4, "runs/gpu/dinov3"),
        ):
            if args.stage not in {"all", name}:
                continue
            stages.append((
                name,
                ["--model", "cas", "--model-name", model_name, "--trainable-blocks", str(blocks),
                 "--image-size", "224"],
                [("ce-cls", "ce", "cls"), ("supcon-alpha", "ce+supcon", "alpha"),
                 ("xsupcon-alpha", "ce+xsupcon", "alpha")],
            ))
    for stage, options, configurations in stages:
        for name, loss, fusion in configurations:
            run(base + options + [
                "--loss", loss, "--fusion", fusion,
                "--output-dir", f"runs/gpu/{stage}/{name}",
            ])
    run([
        "scripts/summarize_cv.py", "--runs", "runs/gpu",
        "--proposed", "xsupcon-alpha", "--output", "research_outputs/cv_summary",
    ])


if __name__ == "__main__":
    main()
