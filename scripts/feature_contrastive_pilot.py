"""Feature-level pilot of the cross-subject contrastive loss (runs on CPU in minutes).

The full CAS model trains a DINOv3 encoder on GPU (src/train_cv.py).  This
pilot isolates the LOSS: the same MLP head is trained on fixed, interpretable
cell descriptors (morphometry + stain histograms) with

    CE            cross-entropy only
    CE+SupCon     + standard supervised contrastive loss
    CE+XS-SupCon  + cross-subject supervised contrastive loss (proposed)

under repeated stratified group k-fold over patients, with the same
subject-balanced P x K sampler, and reports held-out ROC-AUC (cell and
patient level) and the contrastive-differentiation measures on the learned
embedding.  Because the input features are fixed, any change in patient
structure of the embedding is caused by the loss alone.

    python scripts/feature_contrastive_pilot.py --features research_outputs/morphometry/cell_features.csv \
        --output research_outputs/feature_pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from skimage.color import rgb2hed
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.contrastive import SubjectBalancedBatchSampler, SupConLoss  # noqa: E402
from src.embedding_metrics import differentiation_report  # noqa: E402

MORPH = ["cell_area_px", "nucleus_area_px", "nc_ratio", "cell_circularity", "nucleus_solidity",
         "hema_od_nucleus", "chromatin_contrast", "chromatin_homogeneity", "intensity_std_nucleus",
         "cytoplasm_rim_px"]


def stain_histograms(path: str, bins: int = 12) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    cell = rgb.sum(-1) > 0.06
    hed = rgb2hed(np.clip(rgb, 1e-4, 1))[cell]
    gray = rgb.mean(-1)[cell]
    feats = []
    for values, lo, hi in ((hed[:, 0], 0.0, 0.25), (hed[:, 1], -0.05, 0.15), (gray, 0.0, 0.6)):
        h, _ = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
        feats.append(h / max(h.sum(), 1))
    return np.concatenate(feats)


class Head(nn.Module):
    def __init__(self, d_in: int, d_z: int = 32, d_proj: int = 16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, d_z), nn.LayerNorm(d_z))
        self.cls = nn.Linear(d_z, 2)
        self.proj = nn.Sequential(nn.Linear(d_z, d_z), nn.GELU(), nn.Linear(d_z, d_proj))

    def forward(self, x):
        z = self.body(x)
        return z, self.cls(z), nn.functional.normalize(self.proj(z), dim=1)


def run_fold(x_tr, y_tr, s_tr, x_te, mode, seed, epochs=60, lam=0.5, tau=0.1, device="cpu"):
    torch.manual_seed(seed)
    model = Head(x_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss()
    sup = None if mode == "CE" else SupConLoss(tau, "cross_subject" if mode == "CE+XS-SupCon" else "same_class")
    sampler = SubjectBalancedBatchSampler(y_tr, s_tr, subjects_per_batch=8, cells_per_subject=8, seed=seed)
    _, s_codes = np.unique(s_tr, return_inverse=True)
    X, Y, S = (torch.as_tensor(a, device=device) for a in (x_tr.astype(np.float32), y_tr, s_codes))
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        model.train()
        for batch in sampler:
            xb, yb, sb = X[batch], Y[batch], S[batch]
            views = torch.cat([xb + 0.1 * torch.randn_like(xb), xb + 0.1 * torch.randn_like(xb)])
            yv, sv = yb.repeat(2), sb.repeat(2)
            _, logits, emb = model(views)
            loss = ce(logits, yv)
            if sup is not None:
                loss = loss + lam * sup(emb, yv, sv)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        z, logits, _ = model(torch.as_tensor(x_te.astype(np.float32), device=device))
    return torch.softmax(logits, 1)[:, 1].cpu().numpy(), z.cpu().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="cell_features.csv from scripts/cell_morphometry.py")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    args = ap.parse_args(argv)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(f"--device {args.device} requested but PyTorch sees no NVIDIA GPU (torch {torch.__version__})")
        print(f"Using GPU: {torch.cuda.get_device_name(device)}", flush=True)
    df = pd.read_csv(args.features)
    df["subject_id"] = df["subject_id"].astype(str)
    hist = np.stack([stain_histograms(p) for p in df["image"]])
    X = np.hstack([df[MORPH].to_numpy(), hist])
    y = df["label"].to_numpy()
    s = df["subject_id"].to_numpy()
    subjects = df.drop_duplicates("subject_id")[["subject_id", "label"]]

    records = []
    for rep in range(args.repeats):
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=rep)
        for fold, (tr_s, te_s) in enumerate(cv.split(subjects, subjects["label"], subjects["subject_id"])):
            tr = np.isin(s, subjects.iloc[tr_s]["subject_id"]); te = ~tr
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            xtr, xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            for mode in ("CE", "CE+SupCon", "CE+XS-SupCon"):
                prob, z = run_fold(xtr, y[tr], s[tr], xte, mode, seed=1000 * rep + fold, device=device)
                pat = pd.DataFrame({"s": s[te], "y": y[te], "p": prob}).groupby("s").agg(y=("y", "first"), p=("p", "mean"))
                rec = {"repeat": rep, "fold": fold, "mode": mode,
                       "cell_auc": roc_auc_score(y[te], prob),
                       "patient_auc": roc_auc_score(pat["y"], pat["p"]) if pat["y"].nunique() == 2 else np.nan}
                rec.update(differentiation_report(z, y[te], s[te], seed=rep))
                records.append(rec)
        print(f"repeat {rep + 1}/{args.repeats} done", flush=True)
    res = pd.DataFrame(records)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "pilot_runs.csv", index=False)
    cols = ["cell_auc", "patient_auc", "differentiation_index", "class_silhouette", "subject_silhouette",
            "cross_subject_knn", "subject_probe_accuracy", "subject_probe_chance"]
    # Average folds within a repeat first, then report mean +- s.d. over repeats.
    per_rep = res.groupby(["mode", "repeat"])[cols].mean()
    summary = per_rep.groupby("mode").agg(["mean", "std"])
    summary.to_csv(out / "pilot_summary.csv")
    from scipy.stats import wilcoxon
    tests = {}
    for other in ("CE", "CE+SupCon"):
        for c in ("cell_auc", "patient_auc", "differentiation_index", "subject_silhouette", "cross_subject_knn", "subject_probe_accuracy"):
            a = per_rep.loc["CE+XS-SupCon", c].to_numpy(); b = per_rep.loc[other, c].to_numpy()
            tests[f"XS vs {other}: {c}"] = {"mean_diff": float(np.mean(a - b)), "wins": int((a > b).sum()),
                                           "n": int(len(a)), "wilcoxon_p": float(wilcoxon(a, b).pvalue)}
    (out / "pilot_tests.json").write_text(json.dumps(tests, indent=2))
    print(summary.round(3).to_string())
    print(json.dumps(tests, indent=1))
    plot(args.output, n_patients=len(subjects), n_cells=len(df))



def plot(output: str, n_patients: int, n_cells: int) -> None:
    """Figure: per-repeat means with 95% intervals for the three losses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output)
    res = pd.read_csv(out / "pilot_runs.csv")
    per = res.groupby(["mode", "repeat"]).mean(numeric_only=True).reset_index()
    panels = [("patient_auc", "Patient-level ROC-AUC  ↑"), ("differentiation_index", "Differentiation index  ↑"),
              ("subject_silhouette", "Patient clustering (silhouette)  ↓")]
    modes = ["CE", "CE+SupCon", "CE+XS-SupCon"]
    colors = {"CE": "#a3a29d", "CE+SupCon": "#a3a29d", "CE+XS-SupCon": "#2a78d6"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), facecolor="#fcfcfb")
    for ax, (key, title) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        for i, m in enumerate(modes):
            v = per.loc[per["mode"] == m, key].to_numpy()
            mu, half = v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(mu, i, xerr=half, fmt="o", color=colors[m], ms=8, capsize=4, lw=1.6)
            ax.text(mu, i + 0.28, f"{mu:.3f}", ha="center", fontsize=10, color="#0b0b0b")
        ax.set_yticks(range(3), modes if key == "patient_auc" else [""] * 3)
        ax.set_ylim(-0.6, 2.7)
        ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.grid(True, color="#e4e3df")
        ax.set_axisbelow(True)
    fig.suptitle("Feature-level pilot: CE vs CE+SupCon vs CE+XS-SupCon on fixed cell descriptors",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color="#0b0b0b")
    fig.text(0.01, 0.02, f"Mean over {res['repeat'].nunique()} repeats of {res['fold'].nunique()}-fold patient-level CV "
             f"(folds averaged within a repeat); bars = 95% CI. {n_patients} patients, {n_cells} cells.",
             fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(out / "fig_feature_pilot.png", dpi=200, facecolor="#fcfcfb")
    plt.close(fig)


if __name__ == "__main__":
    main()
