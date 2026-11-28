"""Aggregate cross-validated runs into paper-ready tables and figures.

    python scripts/summarize_cv.py --runs runs/cv \
        --proposed cas-xsupcon-alpha --output research_outputs/cv_summary

Each sub-directory of --runs is one configuration produced by src.train_cv.
Outputs:
    table_classification.md/.csv   mean +- sd over folds x seeds, plus pooled
                                   out-of-fold cell AUC and patient-level AUC
                                   with subject-bootstrap 95% CIs
    table_differentiation.md/.csv  contrastive-differentiation measures
    paired_tests.md                proposed vs every other config, paired over
                                   (fold, seed): Wilcoxon signed-rank
    fig_differentiation.png        differentiation index and cross-subject kNN
    fig_tsne_<config>.png          t-SNE of test embeddings (class / subject)
    fig_alpha.png                  alpha distribution by class (alpha configs)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import binary_metrics, patient_level_metrics, subject_bootstrap_metrics  # noqa: E402

CLS_KEYS = ["roc_auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "f1"]
DIFF_KEYS = ["differentiation_index", "class_silhouette", "subject_silhouette",
             "cross_subject_knn", "subject_probe_accuracy", "fisher_ratio"]


def load_config_runs(config_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for run in sorted(config_dir.glob("fold*-seed*")):
        mfile = run / "metrics.json"
        if not mfile.exists():
            continue
        m = json.loads(mfile.read_text())
        row = {"fold": m["fold"], "seed": m["seed"], "ece": m["ece"]}
        row.update({f"cell_{k}": m["cell"][k] for k in CLS_KEYS})
        row.update({f"patient_{k}": m["patient"][k] for k in ("roc_auc", "balanced_accuracy")})
        row.update({f"diff_{k}": m.get("differentiation", {}).get(k, np.nan) for k in DIFF_KEYS})
        if "alpha" in m:
            row.update({f"alpha_{k}": v for k, v in m["alpha"].items()})
        rows.append(row)
        preds.append(pd.read_csv(run / "predictions.csv"))
    return pd.DataFrame(rows), (pd.concat(preds) if preds else pd.DataFrame())


def fmt(series: pd.Series) -> str:
    s = series.dropna()
    return "n/a" if s.empty else f"{s.mean():.3f} ± {s.std(ddof=1) if len(s) > 1 else 0:.3f}"


def pooled(preds: pd.DataFrame) -> dict[str, str]:
    """Out-of-fold metrics per seed (each subject tested once), averaged over seeds."""
    out = {"pooled_cell_auc": [], "pooled_patient_auc": []}
    ci_text = ""
    for seed, g in preds.groupby("seed"):
        y, p, s = g["label"].tolist(), g["probability"].tolist(), g["subject_id"].astype(str).tolist()
        out["pooled_cell_auc"].append(binary_metrics(y, p)["roc_auc"])
        out["pooled_patient_auc"].append(patient_level_metrics(y, p, s)["roc_auc"])
        if not ci_text:
            ci = subject_bootstrap_metrics(y, p, s, 0.5, repetitions=2000, seed=int(seed))["roc_auc"]
            ci_text = f"[{ci['lower']:.3f}, {ci['upper']:.3f}]"
    return {
        "pooled cell ROC-AUC": f"{np.mean(out['pooled_cell_auc']):.3f}",
        "subject-bootstrap 95% CI": ci_text,
        "pooled patient ROC-AUC": f"{np.mean(out['pooled_patient_auc']):.3f}",
    }


def paired_tests(runs: dict[str, pd.DataFrame], proposed: str) -> str:
    """Wilcoxon signed-rank over folds, after averaging each fold over seeds.

    Different seeds re-split the same subjects, so (fold, seed) pairs are not
    independent; averaging over seeds first leaves one value per fold
    position.  With 5 folds the smallest two-sided p is 0.0625, so the
    subject-level paired bootstrap on pooled predictions (``paired_bootstrap``)
    is reported as well.
    """
    from scipy.stats import wilcoxon

    lines = ["| Comparison | Metric | Mean difference | Wins / folds | Wilcoxon p |", "| --- | --- | --- | --- | --- |"]
    base = runs[proposed].groupby("fold").mean(numeric_only=True)
    for name, df in runs.items():
        if name == proposed:
            continue
        other = df.groupby("fold").mean(numeric_only=True)
        common = base.index.intersection(other.index)
        for metric in ("cell_roc_auc", "cell_balanced_accuracy", "diff_differentiation_index", "diff_cross_subject_knn"):
            a, b = base.loc[common, metric], other.loc[common, metric]
            ok = a.notna() & b.notna()
            if ok.sum() < 3:
                continue
            d = (a - b)[ok]
            try:
                p = wilcoxon(a[ok], b[ok]).pvalue
            except ValueError:
                p = float("nan")
            lines.append(f"| {proposed} vs {name} | {metric} | {d.mean():+.3f} | {(d > 0).sum()} / {len(d)} | {p:.3g} |")
    return "\n".join(lines) + "\n"


def paired_bootstrap(preds: dict[str, pd.DataFrame], proposed: str, repetitions: int = 2000) -> str:
    """Subject-level paired bootstrap of the pooled out-of-fold ROC-AUC difference (seed 42 run)."""
    from sklearn.metrics import roc_auc_score

    lines = ["| Comparison | Pooled AUC difference | 95% CI | P(diff <= 0) |", "| --- | --- | --- | --- |"]
    if proposed not in preds:
        return ""
    def first_seed(df):
        return df[df["seed"] == df["seed"].min()].set_index("image")
    a = first_seed(preds[proposed])
    rng = np.random.default_rng(0)
    for name, df in preds.items():
        if name == proposed:
            continue
        b = first_seed(df)
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        aa, bb = a.loc[common], b.loc[common]
        subj = aa["subject_id"].astype(str).to_numpy()
        groups = {c: np.unique(subj[aa["label"].to_numpy() == c]) for c in (0, 1)}
        idx_of = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
        y, pa, pb = aa["label"].to_numpy(), aa["probability"].to_numpy(), bb["probability"].to_numpy()
        point = roc_auc_score(y, pa) - roc_auc_score(y, pb)
        diffs = []
        for _ in range(repetitions):
            pick = np.concatenate([idx_of[s] for c in (0, 1) for s in rng.choice(groups[c], groups[c].size)])
            diffs.append(roc_auc_score(y[pick], pa[pick]) - roc_auc_score(y[pick], pb[pick]))
        diffs = np.asarray(diffs)
        lines.append(f"| {proposed} vs {name} | {point:+.3f} | [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}] | {(diffs <= 0).mean():.3f} |")
    return "\n".join(lines) + "\n"


def tsne_figure(config_dir: Path, out: Path, name: str, max_points: int = 2000) -> None:
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    files = sorted(config_dir.glob("fold*-seed*/embeddings.npz"))
    if not files:
        return
    data = np.load(files[0], allow_pickle=True)
    z, y, s = data["z"].astype(np.float32), data["labels"], data["subjects"].astype(str)
    if len(y) > max_points:
        idx = np.random.default_rng(0).choice(len(y), max_points, replace=False)
        z, y, s = z[idx], y[idx], s[idx]
    xy = TSNE(n_components=2, init="pca", perplexity=min(30, max(2, len(y) // 4)), random_state=0, metric="cosine").fit_transform(z)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for c, label, color in ((0, "normal", "#4C78A8"), (1, "ALL", "#E45756")):
        axes[0].scatter(*xy[y == c].T, s=4, alpha=0.6, label=label, c=color)
    axes[0].legend(markerscale=4)
    axes[0].set_title("coloured by class")
    codes = pd.factorize(s)[0]
    axes[1].scatter(*xy.T, s=4, alpha=0.6, c=codes, cmap="tab20")
    axes[1].set_title(f"coloured by subject ({len(np.unique(s))} test subjects)")
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"t-SNE of held-out embeddings: {name} ({files[0].parent.name})")
    fig.tight_layout()
    fig.savefig(out / f"fig_tsne_{name}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--proposed", default="cas-xsupcon-alpha")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root, out = Path(args.runs), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    runs, preds = {}, {}
    for cfg in sorted(p for p in root.iterdir() if p.is_dir()):
        df, pr = load_config_runs(cfg)
        if not df.empty:
            runs[cfg.name], preds[cfg.name] = df, pr
    if not runs:
        raise SystemExit(f"no finished runs below {root}")

    cls_rows, diff_rows = [], []
    for name, df in runs.items():
        cls_rows.append({"config": name, "runs": len(df),
                         **{k: fmt(df[f"cell_{k}"]) for k in CLS_KEYS},
                         "patient balanced acc.": fmt(df["patient_balanced_accuracy"]),
                         "ECE": fmt(df["ece"]), **pooled(preds[name])})
        diff_rows.append({"config": name, **{k: fmt(df[f"diff_{k}"]) for k in DIFF_KEYS},
                          "alpha normal / ALL": (f"{df['alpha_normal_mean'].mean():.2f} / {df['alpha_all_mean'].mean():.2f}"
                                                 if "alpha_normal_mean" in df else "n/a")})
    for rows, stem in ((cls_rows, "table_classification"), (diff_rows, "table_differentiation")):
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.md").write_text(table.to_markdown(index=False))
        print(table.to_markdown(index=False), "\n")

    if args.proposed in runs:
        text = paired_tests(runs, args.proposed) + "\n" + paired_bootstrap(preds, args.proposed)
        (out / "paired_tests.md").write_text(text)
        print(text)

    import matplotlib.pyplot as plt

    names = list(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "diff_differentiation_index", "Differentiation index (class − subject silhouette)"),
                           (axes[1], "diff_cross_subject_knn", "Cross-subject kNN accuracy")):
        vals = [runs[n][key].dropna() for n in names]
        ax.bar(range(len(names)), [v.mean() for v in vals], yerr=[v.std(ddof=1) if len(v) > 1 else 0 for v in vals],
               color=["#E45756" if n == args.proposed else "#9E9E9E" for n in names], capsize=4)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out / "fig_differentiation.png", dpi=200)
    plt.close(fig)

    alpha_cfgs = [n for n in names if "alpha" in preds[n]]
    if alpha_cfgs:
        fig, ax = plt.subplots(figsize=(6, 4))
        pr = preds[args.proposed] if args.proposed in alpha_cfgs else preds[alpha_cfgs[0]]
        for c, label, color in ((0, "normal", "#4C78A8"), (1, "ALL", "#E45756")):
            ax.hist(pr.loc[pr["label"] == c, "alpha"], bins=40, alpha=0.6, label=label, color=color, density=True)
        ax.set_xlabel("α (weight on CLS token; 1 − α on pooled patches)")
        ax.set_ylabel("density")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig_alpha.png", dpi=200)
        plt.close(fig)

    for name in names:
        tsne_figure(root / name, out, name)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
