"""Subject-level cross-validated training for the Contrastive Alpha Segregator.

One command trains and evaluates every fold x seed of one configuration and
writes, per run:

    <output>/<fold>-<seed>/config.json        every argument + library versions
    <output>/<fold>-<seed>/history.json       per-epoch train/val metrics
    <output>/<fold>-<seed>/predictions.csv    test cells: subject, label, probability, alpha
    <output>/<fold>-<seed>/embeddings.npz     test-cell embeddings z (for t-SNE / probes)
    <output>/<fold>-<seed>/metrics.json       cell-level, patient-level, subject-bootstrap CIs,
                                              ECE, contrastive-differentiation report

Folds are StratifiedGroupKFold over subjects: every subject is tested exactly
once, never appears in its own training or validation data, and the
validation subjects (used for early stopping and the threshold) are drawn
from the training subjects of that fold.

Example (proposed method):
    python -m src.train_cv --csv data/cnmc/split.csv --model cas \
        --model-name facebook/dinov3-vits16-pretrain-lvd1689m \
        --loss ce+xsupcon --fusion alpha --output-dir runs/cv/cas
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .augment import TwoViews, eval_transform, train_transform
from .contrastive import SubjectBalancedBatchSampler, SupConLoss
from .data import load_records
from .embedding_metrics import differentiation_report
from .evaluate import select_threshold
from .metrics import (
    binary_metrics,
    expected_calibration_error,
    patient_level_metrics,
    subject_bootstrap_metrics,
)


# ----------------------------------------------------------------------------- data
class CellSubjectDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, subject_index: dict[str, int], transform):
        self.frame = frame.reset_index(drop=True)
        self.subject_index = subject_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int):
        row = self.frame.iloc[i]
        with Image.open(row["image"]) as image:
            image = self.transform(image.convert("RGB"))
        return image, int(row["label"]), self.subject_index[str(row["subject_id"])]


def fixed_split(frame: pd.DataFrame):
    """Use the CSV's own split column (train/val/test) as a single 'fold'.

    Needed when fine-tuning from an earlier checkpoint that was trained on
    that split: cross-validation would put its training patients into test
    folds and leak.
    """
    if "split" not in frame:
        raise ValueError("--split-mode fixed needs a split column")
    parts = [frame[frame["split"] == name] for name in ("train", "val", "test")]
    if any(p.empty for p in parts):
        raise ValueError("split column must contain train, val and test rows")
    yield 0, *parts


def make_folds(frame: pd.DataFrame, folds: int, seed: int, val_fraction: float):
    """Yield (fold, train_df, val_df, test_df) with subject-disjoint parts."""
    subjects = frame[["subject_id", "label"]].drop_duplicates("subject_id").reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(subjects, subjects["label"], groups=subjects["subject_id"])
    ):
        train_subjects = subjects.iloc[train_idx]
        fit_subj, val_subj = train_test_split(
            train_subjects,
            test_size=val_fraction,
            stratify=train_subjects["label"],
            random_state=seed + fold,
        )
        pick = lambda part: frame[frame["subject_id"].isin(part["subject_id"])]
        yield fold, pick(fit_subj), pick(val_subj), pick(subjects.iloc[test_idx])


# ---------------------------------------------------------------------------- model
def build_model(args) -> nn.Module:
    if args.model == "cas":
        from .models import ContrastiveAlphaSegregator

        model = ContrastiveAlphaSegregator(
            args.model_name,
            fusion=args.fusion,
            trainable_blocks=args.trainable_blocks,
            projection_dim=args.projection_dim,
            dinov3_arch=args.dinov3_arch,
        )
        if args.init_checkpoint:
            from .models import load_initial_weights

            print("init from", args.init_checkpoint, load_initial_weights(model, args.init_checkpoint), flush=True)
        return model
    if args.model == "resnet50":
        from .models import ResNetClassifier

        return ResNetClassifier()
    if args.model == "hybrid":
        from .models import HybridResNetDiffusionClassifier

        return HybridResNetDiffusionClassifier()
    raise ValueError(args.model)


def parameter_groups(model: nn.Module, args):
    backbone, head = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # A classifier that lives inside the encoder (ResNet's new fc) is a head.
        is_backbone = name.startswith("encoder.") and not name.startswith("encoder.fc.")
        (backbone if is_backbone else head).append(p)
    groups = [{"params": head, "lr": args.lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": args.lr_backbone})
    return groups


def forward_all(model: nn.Module, images: torch.Tensor) -> dict[str, torch.Tensor]:
    if hasattr(model, "features"):
        return model.features(images)
    return {"logits": model(images)}


class PenultimateHook:
    """Capture the input of the final linear layer as the embedding for non-CAS models."""

    def __init__(self, model: nn.Module):
        layer = None
        if hasattr(model, "encoder") and isinstance(getattr(model.encoder, "fc", None), nn.Linear):
            layer = model.encoder.fc
        elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            layer = model.classifier[-1]
        self.values: list[torch.Tensor] = []
        self.handle = layer.register_forward_hook(self._hook) if layer is not None else None

    def _hook(self, _module, inputs, _output):
        self.values.append(inputs[0].detach())

    def pop(self) -> torch.Tensor | None:
        """Mean over all calls since the last pop (the hybrid model calls its head per noisy view)."""
        if not self.values:
            return None
        value = torch.stack(self.values).mean(0)
        self.values = []
        return value


# ------------------------------------------------------------------------- training
def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch(model, loader, optimizer, scheduler, ce, supcon, args, device, scaler):
    model.train()
    totals = {"loss": 0.0, "ce": 0.0, "con": 0.0, "n": 0}
    for images, labels, subjects in loader:
        labels, subjects = labels.to(device), subjects.to(device)
        if images.ndim == 5:  # (B, V, C, H, W) -> (B*V, C, H, W)
            views = images.shape[1]
            images = images.flatten(0, 1)
            labels = labels.repeat_interleave(views)
            subjects = subjects.repeat_interleave(views)
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=args.amp and device.type == "cuda"):
            out = forward_all(model, images)
            loss_ce = ce(out["logits"].float(), labels)
            loss_con = torch.zeros((), device=device)
            if supcon is not None:
                # Similarities / tau must stay in fp32 even under autocast.
                with torch.autocast(device.type, enabled=False):
                    loss_con = supcon(out["embedding"].float(), labels, subjects)
            loss = loss_ce + args.lambda_con * loss_con
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        n = labels.numel()
        totals["loss"] += loss.item() * n
        totals["ce"] += loss_ce.item() * n
        totals["con"] += loss_con.item() * n
        totals["n"] += n
    return {k: totals[k] / max(1, totals["n"]) for k in ("loss", "ce", "con")}


@torch.inference_mode()
def predict(model, loader, device, collect_embeddings: bool = False):
    model.eval()
    hook = None if hasattr(model, "features") else PenultimateHook(model)
    labels, subjects, probs, alphas, embeds = [], [], [], [], []
    for images, y, s in loader:
        if hook is not None:
            hook.values = []
        out = forward_all(model, images.to(device))
        probs.append(torch.softmax(out["logits"].float(), 1)[:, 1].cpu())
        labels.append(y)
        subjects.append(s)
        if "alpha" in out:
            alphas.append(out["alpha"].float().cpu())
        if collect_embeddings:
            z = out.get("z") if "z" in out else (hook.pop() if hook else None)
            if z is not None:
                embeds.append(z.float().cpu())
    if hook is not None and hook.handle is not None:
        hook.handle.remove()
    cat = lambda xs: torch.cat(xs).numpy() if xs else None
    return {
        "labels": cat(labels).astype(int),
        "subjects": cat(subjects).astype(int),
        "probabilities": cat(probs),
        "alpha": cat(alphas),
        "embeddings": cat(embeds),
    }


def run_one(args, fold, seed, train_df, val_df, test_df, subject_index, run_dir: Path, device):
    seed_everything(seed)
    model = build_model(args).to(device)
    supcon = None
    if args.loss in {"ce+supcon", "ce+xsupcon"}:
        if args.model != "cas":
            raise ValueError("contrastive losses need --model cas (it has a projection head)")
        rule = "cross_subject" if args.loss == "ce+xsupcon" else "same_class"
        supcon = SupConLoss(args.temperature, rule)

    base_train = train_transform(args.image_size, stain_jitter=not args.no_stain_jitter)
    # Every configuration sees the same two views per cell, so a contrastive
    # term is the only difference between a CE run and a contrastive run.
    train_tf = TwoViews(base_train) if args.views == 2 else base_train
    train_ds = CellSubjectDataset(train_df, subject_index, train_tf)
    common = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    if args.sampler == "subject-balanced":
        sampler = SubjectBalancedBatchSampler(
            train_df["label"].tolist(), train_df["subject_id"].astype(str).tolist(),
            args.subjects_per_batch, args.cells_per_subject, seed,
        )
        train_loader = DataLoader(train_ds, batch_sampler=sampler, **common)
    else:
        sampler = None
        train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **common)
    ev = eval_transform(args.image_size)
    val_loader = DataLoader(CellSubjectDataset(val_df, subject_index, ev), args.eval_batch_size, **common)
    test_loader = DataLoader(CellSubjectDataset(test_df, subject_index, ev), args.eval_batch_size, **common)

    if args.sampler == "random" and args.class_balanced:
        counts = np.bincount(train_df["label"].to_numpy(), minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=device)
        ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    else:
        ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(parameter_groups(model, args), weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    scheduler = cosine_with_warmup(optimizer, args.warmup_epochs * len(train_loader), steps)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda")

    best, best_epoch, history, stale = -np.inf, 0, [], 0
    ckpt = run_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, scheduler, ce, supcon, args, device, scaler)
        val = predict(model, val_loader, device)
        val_metrics = binary_metrics(val["labels"].tolist(), val["probabilities"].tolist())
        score = val_metrics["roc_auc"] if np.isfinite(val_metrics["roc_auc"]) else val_metrics["balanced_accuracy"]
        history.append({"epoch": epoch, "train": train_stats, "val": val_metrics, "seconds": time.time() - t0})
        print(f"[fold {fold} seed {seed}] epoch {epoch} loss={train_stats['loss']:.4f} "
              f"con={train_stats['con']:.4f} val_auc={val_metrics['roc_auc']:.4f} "
              f"val_bacc={val_metrics['balanced_accuracy']:.4f}", flush=True)
        if score > best + 1e-4:
            best, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    val = predict(model, val_loader, device)
    threshold_fallback = False
    try:
        threshold = select_threshold(val["labels"], val["probabilities"], args.minimum_sensitivity)
    except ValueError:  # sensitivity floor unreachable on validation
        threshold = select_threshold(val["labels"], val["probabilities"], None)
        threshold_fallback = True
    inv_subject_val = {v: k for k, v in subject_index.items()}
    val_subjects = [inv_subject_val[i] for i in val["subjects"]]
    val_patient_scores = (pd.DataFrame({"s": val_subjects, "y": val["labels"], "p": val["probabilities"]})
                          .groupby("s").agg(y=("y", "first"), p=("p", "mean")))
    patient_threshold = select_threshold(val_patient_scores["y"], val_patient_scores["p"]) \
        if val_patient_scores["y"].nunique() == 2 else 0.5
    test = predict(model, test_loader, device, collect_embeddings=True)
    inv_subject = {v: k for k, v in subject_index.items()}
    test_subjects = [inv_subject[i] for i in test["subjects"]]

    pred = pd.DataFrame({
        "image": test_df.reset_index(drop=True)["image"],
        "subject_id": test_subjects,
        "label": test["labels"],
        "probability": test["probabilities"],
        "fold": fold,
        "seed": seed,
        "threshold": threshold,
    })
    if test["alpha"] is not None:
        pred["alpha"] = test["alpha"]
    pred.to_csv(run_dir / "predictions.csv", index=False)
    if test["embeddings"] is not None:
        np.savez_compressed(run_dir / "embeddings.npz", z=test["embeddings"].astype(np.float16),
                            labels=test["labels"], subjects=np.asarray(test_subjects))

    y, p = test["labels"].tolist(), test["probabilities"].tolist()
    metrics = {
        "fold": fold, "seed": seed, "best_epoch": best_epoch, "threshold": threshold,
        "threshold_fallback": threshold_fallback, "patient_threshold": patient_threshold,
        "n_test_cells": len(y), "n_test_subjects": int(len(set(test_subjects))),
        "cell": binary_metrics(y, p, threshold),
        "cell_at_0.5": binary_metrics(y, p, 0.5),
        "patient": patient_level_metrics(y, p, test_subjects, patient_threshold),
        "ece": expected_calibration_error(y, p),
        "validation": binary_metrics(val["labels"].tolist(), val["probabilities"].tolist(), threshold),
    }
    if len(set(test_subjects)) >= 4:
        metrics["subject_bootstrap"] = subject_bootstrap_metrics(y, p, test_subjects, threshold, repetitions=1000, seed=seed)
    if test["embeddings"] is not None:
        metrics["differentiation"] = differentiation_report(test["embeddings"], y, test_subjects, seed=seed)
    if test["alpha"] is not None:
        a = test["alpha"]
        lab = np.asarray(y)
        metrics["alpha"] = {
            "mean": float(a.mean()), "normal_mean": float(a[lab == 0].mean()),
            "all_mean": float(a[lab == 1].mean()), "std": float(a.std()),
        }
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    if not args.keep_checkpoints:
        ckpt.unlink(missing_ok=True)
    return metrics


def resolve_device(choice: str) -> torch.device:
    """Pick the NVIDIA GPU explicitly.

    PyTorch's CUDA backend only ever sees NVIDIA GPUs, never an integrated
    Intel/AMD GPU; if no CUDA device is visible the usual cause is a CPU-only
    PyTorch build, which we report instead of silently training on the CPU.
    """
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(choice)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "--device cuda was requested but PyTorch sees no NVIDIA GPU "
                f"(torch {torch.__version__}, CUDA build: {torch.version.cuda}). Install a CUDA build, e.g. "
                "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
            )
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        torch.backends.cudnn.benchmark = True
        print(f"Using GPU {index}: {torch.cuda.get_device_name(index)}", flush=True)
    else:
        print("Using CPU (no NVIDIA GPU visible to PyTorch)", flush=True)
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="CSV with image,label,subject_id (split column ignored)")
    p.add_argument("--image-root", default=".")
    p.add_argument("--model", choices=["cas", "resnet50", "hybrid"], default="cas")
    p.add_argument("--model-name", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--dinov3-arch", default="vits16")
    p.add_argument("--fusion", choices=["alpha", "cls", "patch"], default="alpha")
    p.add_argument("--loss", choices=["ce", "ce+supcon", "ce+xsupcon"], default="ce+xsupcon")
    p.add_argument("--lambda-con", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--views", type=int, choices=[1, 2], default=2)
    p.add_argument("--trainable-blocks", type=int, default=4, help="-1 = full fine-tune, 0 = frozen")
    p.add_argument("--split-mode", choices=["cv", "fixed"], default="cv",
                   help="cv = subject-level k-fold; fixed = the CSV's train/val/test split column")
    p.add_argument("--init-checkpoint", default=None,
                   help="best.pt of an earlier run (ResNet-50, DINO or CAS) to fine-tune from; requires --split-mode fixed")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--only-folds", type=int, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--sampler", choices=["subject-balanced", "random"], default="subject-balanced")
    p.add_argument("--subjects-per-batch", type=int, default=8)
    p.add_argument("--cells-per-subject", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32, help="only for --sampler random")
    p.add_argument("--class-balanced", action="store_true", help="only for --sampler random")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--no-stain-jitter", action="store_true")
    p.add_argument("--minimum-sensitivity", type=float, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto",
                   help="auto (NVIDIA GPU if visible, else CPU) | cuda | cuda:N | cpu")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--max-cells-per-subject", type=int, default=None, help="subsample for smoke tests")
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--output-dir", required=True)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    frame = load_records(args.csv, args.image_root)
    if args.max_cells_per_subject:
        frame = (frame.sample(frac=1.0, random_state=0)
                 .groupby("subject_id").head(args.max_cells_per_subject).reset_index(drop=True))
    subject_index = {s: i for i, s in enumerate(sorted(frame["subject_id"].astype(str).unique()))}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "torch": torch.__version__, "python": platform.python_version(),
              "device": str(device), "n_cells": len(frame), "n_subjects": len(subject_index)}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    if args.init_checkpoint and args.split_mode != "fixed":
        raise SystemExit("--init-checkpoint was trained on a fixed split; use --split-mode fixed "
                         "so its training patients cannot reach a test fold")
    for seed in args.seeds:
        splits = fixed_split(frame) if args.split_mode == "fixed" else make_folds(frame, args.folds, seed, args.val_fraction)
        for fold, train_df, val_df, test_df in splits:
            if args.only_folds is not None and fold not in args.only_folds:
                continue
            run_dir = out / f"fold{fold}-seed{seed}"
            if (run_dir / "metrics.json").exists():
                print(f"skip {run_dir} (done)")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "subjects.json").write_text(json.dumps({
                "train": sorted(train_df["subject_id"].astype(str).unique()),
                "val": sorted(val_df["subject_id"].astype(str).unique()),
                "test": sorted(test_df["subject_id"].astype(str).unique()),
            }, indent=2))
            m = run_one(args, fold, seed, train_df, val_df, test_df, subject_index, run_dir, device)
            print(json.dumps({k: m[k] for k in ("fold", "seed", "best_epoch")} | {
                "test_auc": m["cell"]["roc_auc"], "test_bacc": m["cell"]["balanced_accuracy"],
                "patient_auc": m["patient"]["roc_auc"],
                "diff_index": m.get("differentiation", {}).get("differentiation_index"),
            }), flush=True)


if __name__ == "__main__":
    main()
