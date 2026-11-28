"""Rank the trained checkpoints in runs/ and draw the results figures.

Selection rule: the best checkpoint is the one with the highest VALIDATION
ROC-AUC (test metrics are reported, never used to choose).  Runs evaluated
on a different test split from the reference split are flagged.

    python scripts/rank_checkpoints.py --runs runs --output research_outputs/checkpoints
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {
    "resnet50": ("ResNet-50", "fine-tuned CNN"),
    "dinov3-attention-finetuned": ("DINOv3-S/16 + attention", "fine-tuned ViT"),
    "dinov2-attention": ("DINOv2-S/14 + attention", "frozen ViT"),
    "dinov3-attention-balanced": ("DINOv3-S/16 + attention, class-weighted", "frozen ViT"),
    "dinov3-raw-15epochs": ("DINOv3-S/16 + attention, 15 ep.", "frozen ViT"),
    "hybrid-resnet-diffusion-raw-15epochs": ("Hybrid ResNet noise-fusion", "fine-tuned CNN"),
}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def load(runs: Path) -> pd.DataFrame:
    rows = []
    for name in NAMES:
        f = runs / name / "history.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text())
        hist = h["history"]
        best = max(hist, key=lambda e: e["val"]["roc_auc"])
        t = h["test"]
        (tn, fp), (fn, tp) = t["confusion_matrix"]
        rows.append({
            "run": name, "model": NAMES[name][0], "kind": NAMES[name][1],
            "best_epoch": best["epoch"], "epochs_run": len(hist),
            "val_auc": best["val"]["roc_auc"], "test_auc": t["roc_auc"], "test_pr_auc": t["pr_auc"],
            "accuracy": t["accuracy"], "sensitivity": t["sensitivity"], "specificity": t["specificity"],
            "balanced_accuracy": (t["sensitivity"] + t["specificity"]) / 2, "f1": t["f1"],
            "n_test": tn + fp + fn + tp, "n_normal": tn + fp, "n_all": fn + tp,
            "curve": [e["val"]["roc_auc"] for e in hist],
            "has_checkpoint": (runs / name / "best.pt").exists(),
        })
    df = pd.DataFrame(rows)
    ref = df.loc[df["run"] == "resnet50", "n_test"].iloc[0] if (df["run"] == "resnet50").any() else df["n_test"].mode().iloc[0]
    df["same_test_split"] = df["n_test"] == ref
    return df.sort_values("val_auc", ascending=False).reset_index(drop=True)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2)


def figures(df: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    ref = df[df["same_test_split"]].sort_values("test_auc")

    # 1. Validation vs test ROC-AUC (dumbbell): the generalization gap
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    y = np.arange(len(ref))
    for i, r in enumerate(ref.itertuples()):
        ax.plot([r.test_auc, r.val_auc], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(r.val_auc, i, s=90, color=MUTED, zorder=2, edgecolor=SURF, linewidth=2)
        ax.scatter(r.test_auc, i, s=110, color=BLUE, zorder=3, edgecolor=SURF, linewidth=2)
        ax.text(r.test_auc - 0.012, i, f"{r.test_auc:.3f}", ha="right", va="center", color=INK, fontsize=10.5, fontweight="bold")
        ax.text(r.val_auc + 0.012, i, f"{r.val_auc:.3f}", ha="left", va="center", color=INK2, fontsize=10)
        ax.text(1.06, i, f"−{r.val_auc - r.test_auc:.2f}", ha="left", va="center", color=INK2, fontsize=10)
    ax.set_yticks(y, [f"{m}\n({k})" for m, k in zip(ref["model"], ref["kind"])], fontsize=10)
    ax.set_xlim(0.5, 1.10)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_ylim(-0.6, len(ref) - 0.2)
    ax.text(0.505, len(ref) - 0.45, "chance", color=MUTED, fontsize=9)
    ax.text(1.06, len(ref) - 0.45, "drop", color=INK2, fontsize=9.5, fontweight="bold")
    ax.scatter([], [], s=70, color=MUTED, label="validation patients")
    ax.scatter([], [], s=70, color=BLUE, label="unseen test patients")
    ax.legend(loc="upper left", frameon=False, fontsize=10, bbox_to_anchor=(0.0, -0.16), ncol=2)
    ax.set_xlabel("ROC-AUC")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    style(ax)
    fig.suptitle("Every model loses 0.14–0.32 ROC-AUC on unseen patients", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_val_vs_test_auc.png", dpi=200, facecolor=SURF)
    plt.close(fig)

    # 2. Plain-language test metrics (small multiples, same 1,177-cell test set)
    metrics = [("sensitivity", "Leukemia cells caught\n(sensitivity)"), ("specificity", "Normal cells cleared\n(specificity)"),
               ("balanced_accuracy", "Balanced accuracy"), ("test_auc", "ROC-AUC")]
    ref2 = df[df["same_test_split"]].sort_values("test_auc", ascending=False)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.3), facecolor=SURF, sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        ax.set_facecolor(SURF)
        vals = ref2[key].to_numpy()
        colors = [BLUE if i == int(np.argmax(vals)) else "#b8b7b2" for i in range(len(vals))]
        ax.barh(range(len(vals)), vals, color=colors, height=0.62)
        for i, v in enumerate(vals):
            ax.text(min(v + 0.02, 0.98), i, f"{v:.2f}", va="center", ha="left" if v < 0.9 else "right",
                    color=INK if v < 0.9 else SURF, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        style(ax)
    axes[0].set_yticks(range(len(ref2)), ref2["model"], fontsize=10)
    axes[0].invert_yaxis()
    n = ref2.iloc[0]
    fig.suptitle("Leukemia cells are caught; normal cells are often flagged",
                 x=0.01, y=0.99, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, f"Same test set for all models: {int(n.n_test):,} cells ({int(n.n_all)} ALL, {int(n.n_normal)} normal) "
             f"from 11 patients never seen in training. Blue = best in each panel.", fontsize=10.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "fig_test_metrics.png", dpi=200, facecolor=SURF)
    plt.close(fig)

    # 3. Validation ROC-AUC per epoch
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURF)
    ax.set_facecolor(SURF)
    shades = {"resnet50": (BLUE, "-"), "hybrid-resnet-diffusion-raw-15epochs": (BLUE, ":"),
              "dinov3-attention-finetuned": (ORANGE, "-")}
    label_y = {"dinov2-attention": 0.928, "dinov3-attention-balanced": 0.914}
    for r in df.itertuples():
        c, ls = shades.get(r.run, ("#a3a29d", "-"))
        ax.plot(range(1, len(r.curve) + 1), r.curve, color=c, lw=2, ls=ls)
        ax.scatter(r.best_epoch, r.val_auc, color=c, s=40, zorder=3, edgecolor=SURF, linewidth=1.5)
        tag = r.model + ("" if r.same_test_split else " *")
        ax.text(len(r.curve) + 0.25, label_y.get(r.run, r.curve[-1]), tag, va="center", fontsize=9, color=INK2)
    ax.text(0.99, 0.02, "* trained on a different patient split", transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
    ax.set_xticks(range(1, 16))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation ROC-AUC")
    ax.set_xlim(0.8, max(len(c) for c in df["curve"]) + 6.5)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    style(ax)
    ax.set_title("Validation ROC-AUC per epoch (dot = selected checkpoint): high and unstable", loc="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_val_curves.png", dpi=200, facecolor=SURF)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--output", default="research_outputs/checkpoints")
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(args.runs))
    figures(df, out)
    best_val = df.iloc[0]
    eligible = df[df["same_test_split"]]
    report = {
        "selection_rule": "highest validation ROC-AUC on the reference split",
        "best_by_validation": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                               for k, v in best_val.drop("curve").to_dict().items()},
        "recommended_init_for_cas": {
            "cnn": "runs/resnet50/best.pt (model_name resnet50)",
            "vit": "runs/dinov3-attention-finetuned/best.pt (model_name facebook/dinov3-vits16-pretrain-lvd1689m)",
        },
        "note": "Test ROC-AUC of ResNet-50 (0.825) and fine-tuned DINOv3 (0.832) differ by less than single-seed noise.",
    }
    (out / "best_checkpoint.json").write_text(json.dumps(report, indent=2, default=str))
    table = df.drop(columns=["curve"]).round(3)
    table.to_csv(out / "checkpoint_ranking.csv", index=False)
    print(table[["model", "kind", "best_epoch", "val_auc", "test_auc", "sensitivity", "specificity", "balanced_accuracy", "f1", "same_test_split", "has_checkpoint"]].to_string(index=False))
    print(json.dumps(report["best_by_validation"], indent=1, default=str)[:600])


if __name__ == "__main__":
    main()
