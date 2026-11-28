from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .data import CellDataset, load_records
from .evaluate import evaluate_model
from .metrics import binary_metrics
from .models import DinoClassifier, HybridResNetDiffusionClassifier, ResNetClassifier


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    labels, probabilities, losses = [], [], []
    for images, targets in tqdm(loader, leave=False):
        images, targets = images.to(device), targets.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(loss.item() * len(targets))
        labels.extend(targets.cpu().tolist())
        probabilities.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
    result = binary_metrics(labels, probabilities)
    result["loss"] = float(sum(losses) / len(loader.dataset))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument(
        "--model",
        choices=["resnet50", "hybrid-resnet-diffusion", "dino"],
        default="resnet50",
    )
    parser.add_argument("--model-name", help="Hugging Face/local vision checkpoint for --model dino")
    parser.add_argument(
        "--dinov3-arch",
        default="vitb16",
        help="Architecture for a Meta DINOv3 .pth checkpoint (currently vitb16).",
    )
    parser.add_argument("--attention-pooling", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--output-dir", default="runs/experiment")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--class-balanced",
        action="store_true",
        help="Use inverse-frequency class weights to reduce majority-class bias.",
    )
    parser.add_argument(
        "--minimum-sensitivity",
        type=float,
        default=None,
        help="Select the final threshold on validation data subject to this sensitivity.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    frame = load_records(args.csv, args.image_root)
    if "split" not in frame:
        raise ValueError("CSV must contain a split column; run scripts/make_split.py first")
    train_frame, val_frame, test_frame = (frame[frame["split"] == name] for name in ("train", "val", "test"))
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loaders = {
        "train": DataLoader(CellDataset(train_frame, train_transform), args.batch_size, shuffle=True, num_workers=args.workers),
        "val": DataLoader(CellDataset(val_frame, eval_transform), args.batch_size, num_workers=args.workers),
        "test": DataLoader(CellDataset(test_frame, eval_transform), args.batch_size, num_workers=args.workers),
    }
    if args.model == "dino":
        if not args.model_name:
            raise ValueError("--model-name is required when --model dino")
        model = DinoClassifier(
            args.model_name,
            args.attention_pooling,
            args.freeze_backbone,
            dinov3_arch=args.dinov3_arch,
        )
    elif args.model == "hybrid-resnet-diffusion":
        model = HybridResNetDiffusionClassifier()
    else:
        model = ResNetClassifier()
    from .train_cv import resolve_device
    device = resolve_device("auto")
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    if args.class_balanced:
        counts = np.bincount(train_frame["label"].to_numpy(), minlength=2).astype(np.float32)
        weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_metrics = run_epoch(model, loaders["val"], criterion, device)
        score = float(val_metrics["roc_auc"]) if np.isfinite(val_metrics["roc_auc"]) else float(val_metrics["f1"])
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(f"epoch={epoch} val_roc_auc={val_metrics['roc_auc']:.4f} val_f1={val_metrics['f1']:.4f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), output_dir / "best.pt")
    model.load_state_dict(torch.load(output_dir / "best.pt", map_location=device, weights_only=True))
    thresholded = evaluate_model(
        model,
        loaders["val"],
        loaders["test"],
        device,
        minimum_sensitivity=args.minimum_sensitivity,
    )
    evaluation = {
        "threshold": thresholded["threshold"],
        "validation": thresholded["validation"],
        "test": thresholded["test"],
    }
    (output_dir / "history.json").write_text(
        json.dumps({"history": history, **evaluation}, indent=2)
    )
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
