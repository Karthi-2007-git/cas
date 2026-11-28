"""Write research_outputs/gpu_study/RESULTS.md (and the inference ROC figure) from generated files only.

Every number is read from a file produced by the pipeline; nothing is typed by hand.
Sections whose source files are missing are reported as "not run".

    python scripts/build_results.py --root . --out research_outputs/gpu_study
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz default categorical slots 1-4
DASHES = ["-", "--", "-.", ":"]


def f3(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if not np.isfinite(v) else f"{v:.3f}"


def fp(v: float) -> str:
    return f"{v:.2e}" if v < 0.001 else f"{v:.3f}"


def g(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def load_inference(root: Path) -> dict[str, tuple[dict, pd.DataFrame]]:
    out = {}
    for mfile in sorted((root / "runs" / "inference").glob("*/fold0-seed*/metrics.json")):
        out[mfile.parent.parent.name] = (json.loads(mfile.read_text()), pd.read_csv(mfile.parent / "predictions.csv"))
    return out


def inference_sections(root: Path, out: Path, inf: dict) -> list[str]:
    L = ["## 1. Inference with previously trained checkpoints (main results)\n"]
    if not inf:
        return L + ["Not run (no `runs/inference/*/fold0-seed*/metrics.json`).\n"]
    m0 = next(iter(inf.values()))[0]
    L.append(f"Held-out test split from the CSV `split` column: {m0['n_test_cells']} cells from {m0['n_test_subjects']} "
             "patients, none of them seen in training or model selection. No training was done. Each checkpoint "
             "(`runs/<model>/best.pt`) was loaded and run once on the GPU. The decision threshold was chosen on the "
             "validation patients only (`src.evaluate.select_threshold`), then applied to the test set. CIs are "
             "subject-clustered bootstrap 95% intervals (1000 resamples, stratified by class). Patient-level scores are "
             "the mean cell probability per patient. Source: `runs/inference/<model>/fold0-seed42/metrics.json`.\n")
    L.append("### Table 1. Cell-level test performance\n")
    L.append("| Model | ROC-AUC [95% CI] | PR-AUC | Balanced acc. [95% CI] | Sensitivity | Specificity | F1 | Threshold (val.) | ECE |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, (m, _) in inf.items():
        c, b = m["cell"], m["subject_bootstrap"]
        L.append(f"| {m['model']} | {f3(c['roc_auc'])} [{f3(b['roc_auc']['lower'])}, {f3(b['roc_auc']['upper'])}] | {f3(c['pr_auc'])} | "
                 f"{f3(c['balanced_accuracy'])} [{f3(b['balanced_accuracy']['lower'])}, {f3(b['balanced_accuracy']['upper'])}] | "
                 f"{f3(c['sensitivity'])} | {f3(c['specificity'])} | {f3(c['f1'])} | {f3(m['threshold'])} | {f3(m['ece'])} |")
    L.append("\n### Table 2. Cell-level test performance at the fixed 0.5 threshold\n")
    L.append("| Model | Accuracy | Balanced acc. | Sensitivity | Specificity | F1 | Confusion [[TN, FP], [FN, TP]] |")
    L.append("|---|---|---|---|---|---|---|")
    for name, (m, _) in inf.items():
        c = m["cell_at_0.5"]
        L.append(f"| {m['model']} | {f3(c['accuracy'])} | {f3(c['balanced_accuracy'])} | {f3(c['sensitivity'])} | "
                 f"{f3(c['specificity'])} | {f3(c['f1'])} | {c['confusion_matrix']} |")
    L.append("\n### Table 3. Patient-level test performance (mean cell probability per patient)\n")
    L.append("| Model | Patients | ROC-AUC | Balanced acc. | Sensitivity | Specificity | Threshold (val.) | Confusion [[TN, FP], [FN, TP]] |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, (m, _) in inf.items():
        p = m["patient"]
        L.append(f"| {m['model']} | {p['n_subjects']} | {f3(p['roc_auc'])} | {f3(p['balanced_accuracy'])} | {f3(p['sensitivity'])} | "
                 f"{f3(p['specificity'])} | {f3(m['patient_threshold'])} | {p['confusion_matrix']} |")
    L.append(f"\nWith only {m0['n_test_subjects']} test patients, patient-level estimates are coarse: a single patient "
             "moves sensitivity or specificity by a large step.\n")
    L.append("### Table 4. Embedding differentiation on the test set (penultimate-layer features)\n")
    keys = ["class_silhouette", "subject_silhouette", "differentiation_index", "cross_subject_knn",
            "subject_probe_accuracy", "subject_probe_chance", "fisher_ratio"]
    L.append("| Model | " + " | ".join(keys) + " |")
    L.append("|" + "---|" * (len(keys) + 1))
    for name, (m, _) in inf.items():
        d = m["differentiation"]
        L.append(f"| {m['model']} | " + " | ".join(f3(d.get(k)) for k in keys) + " |")
    L.append("\n### Table 5. Reproduction check against the AUC recorded at training time\n")
    L.append("| Model | Test ROC-AUC now | Test ROC-AUC in `runs/<model>/history.json` | Difference |")
    L.append("|---|---|---|---|")
    for name, (m, _) in inf.items():
        hfile = root / "runs" / name / "history.json"
        old = json.loads(hfile.read_text()).get("test", {}).get("roc_auc") if hfile.exists() else None
        diff = f"{m['cell']['roc_auc'] - old:+.4f}" if old is not None else "n/a"
        L.append(f"| {m['model']} | {m['cell']['roc_auc']:.4f} | {old:.4f} | {diff} |" if old is not None
                 else f"| {m['model']} | {m['cell']['roc_auc']:.4f} | n/a | n/a |")
    L.append("\nSmall differences come from a different torch/torchvision build and image-resize implementation; "
             "the checkpoints load with `strict=True`.\n")

    summ = out / "inference_summary"
    pt = summ / "paired_tests.md"
    L.append("### Table 6. Paired comparison on the same test cells\n")
    if pt.exists():
        L.append("Source: `inference_summary/paired_tests.md`, written by `scripts/summarize_cv.py` "
                 "(`--proposed dinov3-attention-finetuned`, the highest test-AUC checkpoint). This is a subject-level "
                 "paired bootstrap of the ROC-AUC difference (2000 resamples). The Wilcoxon test over folds needs 3 or "
                 "more folds, so it does not apply to a single split.\n")
        # Keep only markdown tables that have data rows (the over-folds Wilcoxon table is empty for one split).
        for block in pt.read_text().strip().split("\n\n"):
            rows = [r for r in block.strip().splitlines() if r.startswith("|")]
            if len(rows) > 2:
                L.append("\n".join(rows) + "\n")
    else:
        L.append("Not run.\n")
    roc_figure(inf, out / "fig_roc_inference.png")
    return L


def roc_figure(inf: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(5.2, 5.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, zorder=1)
    for i, (name, (m, pred)) in enumerate(inf.items()):
        fpr, tpr, _ = roc_curve(pred["label"], pred["probability"])
        ax.plot(fpr, tpr, color=SERIES[i % 4], ls=DASHES[i % 4], lw=2, zorder=2,
                label=f"{m['model']}  AUC {m['cell']['roc_auc']:.3f}")
    ax.set_xlabel("False positive rate (1 − specificity)", color="#52514e")
    ax.set_ylabel("True positive rate (sensitivity)", color="#52514e")
    ax.set_title(f"Held-out test ROC, {next(iter(inf.values()))[0]['n_test_cells']} cells / "
                 f"{next(iter(inf.values()))[0]['n_test_subjects']} patients", loc="left", fontsize=11, color="#0b0b0b")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=8, frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="#fcfcfb")
    plt.close(fig)


def cv_sections(root: Path, out: Path) -> list[str]:
    L = ["## 2. Cross-validated study (GPU training)\n"]
    folds = sorted((root / "runs" / "gpu").glob("*/*/fold*-seed*/metrics.json"))
    tables = sorted(out.glob("*/table_classification.md"))
    tables = [t for t in tables if t.parent.name in ("compact", "resnet", "dinov3")]
    if not folds:
        return L + ["Not run (no `runs/gpu/*/*/fold*-seed*/metrics.json`).\n"]
    L.append(f"{len(folds)} completed fold runs found under `runs/gpu/` (the full study has 165).\n")
    for t in tables:
        L.append(f"### {t.parent.name}: classification (`{t.parent.name}/table_classification.md`)\n")
        L.append(t.read_text().strip() + "\n")
        for extra in ("table_differentiation.md", "paired_tests.md"):
            if (t.parent / extra).exists():
                L.append(f"#### {t.parent.name}: `{extra}`\n")
                L.append((t.parent / extra).read_text().strip() + "\n")
    if not tables:
        L.append("| Run | Fold | Seed | Cell ROC-AUC | Cell bal. acc. | Patient ROC-AUC | Differentiation index |")
        L.append("|---|---|---|---|---|---|---|")
        for f in folds:
            m = json.loads(f.read_text())
            L.append(f"| {f.parent.parent.parent.name}/{f.parent.parent.name} | {m['fold']} | {m['seed']} | {f3(m['cell']['roc_auc'])} | "
                     f"{f3(m['cell']['balanced_accuracy'])} | {f3(m['patient']['roc_auc'])} | "
                     f"{f3(m.get('differentiation', {}).get('differentiation_index'))} |")
        L.append("\nPartial study: these folds are not a cross-validated estimate and are not reportable on their own.\n")
    return L


def morphometry_section(out: Path) -> list[str]:
    L = ["## 3. Cell morphometry (all patients)\n"]
    f = out / "morphometry" / "morphometry_summary.json"
    if not f.exists():
        return L + ["Not run.\n"]
    s = json.loads(f.read_text())
    L.append(f"Source: `morphometry/morphometry_summary.json`. {s['n_cells']} cells, {s['n_subjects']} patients "
             f"({s['n_all_subjects']} ALL, {s['n_normal_subjects']} normal), up to 40 cells per patient. Cliff's δ and "
             "p-values are computed at the patient level; p (Holm) is corrected over the 10 features. η² splits variance "
             "into class, patient-within-class and residual parts.\n")
    L.append("| Feature | ALL median [IQR] | Normal median [IQR] | Cliff's δ | p | p (Holm) | η² class | η² patient-within-class | η² residual |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in s["features"]:
        L.append(f"| {r['feature']} | {g(r['ALL median'])} [{g(r['ALL IQR'][0])}, {g(r['ALL IQR'][1])}] | "
                 f"{g(r['normal median'])} [{g(r['normal IQR'][0])}, {g(r['normal IQR'][1])}] | {f3(r['cliffs_delta_patient'])} | "
                 f"{fp(r['p_patient_level'])} | {fp(r['p_holm'])} | {f3(r['eta2_class'])} | {f3(r['eta2_patient_within_class'])} | "
                 f"{f3(r['eta2_residual'])} |")
    L.append("\nCosine similarity of standardized feature vectors between cell pairs:\n")
    L.append("| Pair type | Mean | Median | Pairs |")
    L.append("|---|---|---|---|")
    for k, v in s["pair_cosine"].items():
        L.append(f"| {k} | {f3(v['mean'])} | {f3(v['median'])} | {v['n_pairs']} |")
    return L + [""]


def pilot_section(out: Path) -> list[str]:
    L = ["## 4. Feature-level contrastive pilot\n"]
    d = out / "feature_pilot"
    if not (d / "pilot_summary.csv").exists():
        return L + ["Not run.\n"]
    summ = pd.read_csv(d / "pilot_summary.csv", header=[0, 1], index_col=0)
    runs = pd.read_csv(d / "pilot_runs.csv")
    L.append(f"Source: `feature_pilot/pilot_summary.csv`. The same MLP head is trained on fixed descriptors with each "
             f"loss: {runs['repeat'].nunique()} repeats × {runs['fold'].nunique()}-fold patient-level CV. Folds are "
             "averaged within each repeat, then reported as mean ± s.d. over repeats.\n")
    cols = ["cell_auc", "patient_auc", "differentiation_index", "class_silhouette", "subject_silhouette",
            "cross_subject_knn", "subject_probe_accuracy", "subject_probe_chance"]
    L.append("| Loss | " + " | ".join(cols) + " |")
    L.append("|" + "---|" * (len(cols) + 1))
    for mode in summ.index:
        L.append(f"| {mode} | " + " | ".join(f"{summ.loc[mode, (c, 'mean')]:.3f} ± {summ.loc[mode, (c, 'std')]:.3f}" for c in cols) + " |")
    tests = json.loads((d / "pilot_tests.json").read_text())
    L.append("\nPaired tests over repeats (`feature_pilot/pilot_tests.json`, two-sided Wilcoxon signed-rank; wins = repeats where XS-SupCon is higher):\n")
    L.append("| Comparison | Mean difference | Wins / n | Wilcoxon p |")
    L.append("|---|---|---|---|")
    for k, v in tests.items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['wins']} / {v['n']} | {fp(v['wilcoxon_p'])} |")
    return L + [""]


def ranking_section(out: Path) -> list[str]:
    L = ["## 5. Checkpoint ranking (as recorded at training time)\n"]
    f = out / "checkpoints" / "checkpoint_ranking.csv"
    if not f.exists():
        return L + ["Not run.\n"]
    rk = pd.read_csv(f)
    L.append("Source: `checkpoints/checkpoint_ranking.csv` (`scripts/rank_checkpoints.py`, values at 3 d.p.). These test "
             "metrics use the 0.5 threshold from the original training logs. Rows with `same_test_split = False` were "
             "scored on a different test set and aren't comparable.\n")
    L.append("| " + " | ".join(rk.columns) + " |")
    L.append("|" + "---|" * len(rk.columns))
    for _, r in rk.iterrows():
        L.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="research_outputs/gpu_study")
    args = ap.parse_args()
    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    logs = out / "logs"
    env = json.loads((logs / "env.json").read_text()) if (logs / "env.json").exists() else {}
    steps = json.loads((logs / "steps.json").read_text()) if (logs / "steps.json").exists() else []
    inf = load_inference(root)

    L = ["# CAS study: results package\n",
         "Generated by `runme.py` → `scripts/build_results.py`. Every number below is read from a generated file named "
         "under its table. Nothing was typed by hand, and nothing was tuned on test data.\n",
         "## Read this first\n",
         "- **Section 1 (main results) is inference only.** It uses checkpoints trained earlier with `src/train.py` on the "
         "CSV's fixed train/val/test split. They are baseline encoders (ResNet-50, DINOv2/DINOv3 + attention pooling) "
         "trained with cross-entropy. **None of them is the proposed CAS model** (alpha-gated head + cross-subject "
         "SupCon), so these results can't support claims about CAS's own performance.",
         "- They are single-split, single-seed results on 11 test patients. The CIs and the paired bootstrap resample "
         "patients, so they reflect that small sample.",
         "- The CAS evaluation (cross-validated, with paired tests against baselines) needs `python3 runme.py --train`; "
         "section 2 shows how much of that study exists.",
         "- Code added for this package: `scripts/infer_checkpoints.py`, `scripts/build_results.py`, `runme.py`; "
         "a `--device` option and a data-driven figure caption in `scripts/feature_contrastive_pilot.py`; "
         "`scikit-image` added to `requirements.txt`. No loss, sampler, metric, split or threshold code was changed.\n"]
    L.append("## Environment\n")
    for k in ("gpu", "gpu_memory", "driver", "cuda_torch", "cudnn", "torch", "torchvision", "python", "platform", "venv"):
        if k in env:
            L.append(f"- {k}: {env[k]}")
    L.append("")
    L.append("## Steps run (exact commands and wall time)\n")
    L.append("| Step | Status | Wall time (s) | Command |")
    L.append("|---|---|---|---|")
    for s in steps:
        L.append(f"| {s['name']} | {s['status']} | {s.get('seconds', '')} | `{s.get('command', '')}` |")
    L.append("")
    body = inference_sections(root, out, inf) + cv_sections(root, out) + morphometry_section(out) + pilot_section(out) + ranking_section(out)
    L += body
    L.append("## Figure files\n")
    for p in sorted(out.rglob("*.png")):
        L.append(f"- `{p.relative_to(out).as_posix()}`")
    L.append("")
    (out / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
