"""Quantitative ALL-vs-normal cell morphometry and patient-effect analysis.

For every cell image (segmented C-NMC cell on black background) this script
measures interpretable descriptors, then asks two questions:

1. Which descriptors differ between ALL and normal cells?  Tested at the
   PATIENT level (Mann-Whitney U on per-patient medians) to avoid
   pseudo-replication; Cliff's delta is the effect size.
2. How much of each descriptor's variance is explained by the patient rather
   than the class?  (nested variance decomposition: eta^2_class vs
   eta^2_patient|class).  A large patient share is the "patient shortcut"
   that the cross-subject contrastive loss is designed to remove.

It also reports cosine similarities between standardised descriptor vectors
for three pair types: same patient, same class but different patient, and
different class.

    python scripts/cell_morphometry.py --csv data/cnmc/split.csv \
        --image-root data/cnmc --output research_outputs/morphometry
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import mannwhitneyu
from skimage.color import rgb2hed
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FEATURES = {
    "cell_area_px": "Cell area (px)",
    "nucleus_area_px": "Nucleus area (px)",
    "nc_ratio": "Nucleus : cell area",
    "cell_circularity": "Cell circularity",
    "nucleus_solidity": "Nucleus solidity",
    "hema_od_nucleus": "Haematoxylin OD (nucleus)",
    "chromatin_contrast": "Chromatin GLCM contrast",
    "chromatin_homogeneity": "Chromatin GLCM homogeneity",
    "intensity_std_nucleus": "Nuclear intensity s.d.",
    "cytoplasm_rim_px": "Cytoplasm rim width (px)",
}


def describe(path: str) -> dict[str, float]:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    cell = rgb.sum(-1) > 0.06
    cell = ndi.binary_fill_holes(ndi.binary_opening(cell, iterations=2))
    lab = label(cell)
    if lab.max() == 0:
        return {}
    largest = max(regionprops(lab), key=lambda r: r.area)
    cell = lab == largest.label
    hed = rgb2hed(np.clip(rgb, 1e-4, 1))
    h = hed[..., 0]
    gray = rgb.mean(-1)
    # Nucleus = darker, haematoxylin-rich part of the cell (Otsu inside the cell).
    t = threshold_otsu(gray[cell])
    nucleus = cell & (gray <= t)
    nucleus = ndi.binary_fill_holes(ndi.binary_opening(nucleus, iterations=2))
    nlab = label(nucleus)
    if nlab.max() == 0:
        return {}
    nuc_r = max(regionprops(nlab), key=lambda r: r.area)
    nucleus = nlab == nuc_r.label
    cell_area, nuc_area = float(cell.sum()), float(nucleus.sum())
    perim = max(largest.perimeter, 1.0)
    # GLCM on the nucleus bounding box, 32 grey levels, background excluded by masking to 0.
    r0, c0, r1, c1 = nuc_r.bbox
    patch = (gray[r0:r1, c0:c1] * 31).astype(np.uint8) + 1
    patch[~nucleus[r0:r1, c0:c1]] = 0
    glcm = graycomatrix(patch, [1, 2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=33, symmetric=True)
    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0
    glcm = glcm.astype(np.float64) / np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1)
    dist = ndi.distance_transform_edt(cell)
    rim = cell & ~nucleus
    return {
        "cell_area_px": cell_area,
        "nucleus_area_px": nuc_area,
        "nc_ratio": nuc_area / cell_area,
        "cell_circularity": float(4 * np.pi * cell_area / perim**2),
        "nucleus_solidity": float(nuc_r.solidity),
        "hema_od_nucleus": float(h[nucleus].mean()),
        "chromatin_contrast": float(graycoprops(glcm, "contrast").mean()),
        "chromatin_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "intensity_std_nucleus": float(gray[nucleus].std()),
        "cytoplasm_rim_px": float(np.median(dist[rim])) if rim.any() else 0.0,
    }


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (a.size * b.size))


def variance_shares(df: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """Nested decomposition: total SS = class SS + patient-within-class SS + cell SS."""
    x = df[col].to_numpy()
    grand = x.mean()
    ss_total = ((x - grand) ** 2).sum()
    ss_class = sum(len(g) * (g[col].mean() - grand) ** 2 for _, g in df.groupby("label"))
    ss_patient = sum(
        len(g) * (g[col].mean() - df.loc[df["label"] == g["label"].iloc[0], col].mean()) ** 2
        for _, g in df.groupby("subject_id")
    )
    return ss_class / ss_total, ss_patient / ss_total, 1 - (ss_class + ss_patient) / ss_total


def pair_similarities(df: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    z = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    z = z.to_numpy(dtype=np.float64, copy=True)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    sim = z @ z.T
    y, s = df["label"].to_numpy(), df["subject_id"].astype(str).to_numpy()
    iu = np.triu_indices(len(df), 1)
    same_s = (s[:, None] == s[None, :])[iu]
    same_y = (y[:, None] == y[None, :])[iu]
    v = sim[iu]
    return {
        "same patient": v[same_s],
        "same class, other patient": v[same_y & ~same_s],
        "different class": v[~same_y],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image-root", default=".")
    ap.add_argument("--max-cells-per-subject", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    from src.data import load_records

    frame = load_records(args.csv, args.image_root)
    if args.max_cells_per_subject:
        frame = frame.sort_values("image").groupby("subject_id").head(args.max_cells_per_subject)
    rows = []
    for rec in frame.itertuples():
        d = describe(rec.image)
        if d:
            rows.append({"image": rec.image, "subject_id": str(rec.subject_id), "label": int(rec.label), **d})
    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cell_features.csv", index=False)

    per_patient = df.groupby(["subject_id", "label"])[list(FEATURES)].median().reset_index()
    stats = []
    for col, name in FEATURES.items():
        a = per_patient.loc[per_patient["label"] == 1, col]
        b = per_patient.loc[per_patient["label"] == 0, col]
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
        eta_c, eta_p, eta_r = variance_shares(df, col)
        stats.append({
            "feature": name, "key": col,
            "ALL median": float(df.loc[df["label"] == 1, col].median()),
            "ALL IQR": [float(df.loc[df["label"] == 1, col].quantile(q)) for q in (0.25, 0.75)],
            "normal median": float(df.loc[df["label"] == 0, col].median()),
            "normal IQR": [float(df.loc[df["label"] == 0, col].quantile(q)) for q in (0.25, 0.75)],
            "cliffs_delta_patient": cliffs_delta(a.to_numpy(), b.to_numpy()),
            "p_patient_level": float(p),
            "eta2_class": eta_c, "eta2_patient_within_class": eta_p, "eta2_residual": eta_r,
        })
    # Holm correction over the descriptors.
    order = np.argsort([s["p_patient_level"] for s in stats])
    m = len(stats)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * stats[i]["p_patient_level"]))
        stats[i]["p_holm"] = running
    sims = pair_similarities(df, list(FEATURES))
    summary = {
        "n_cells": int(len(df)), "n_subjects": int(df["subject_id"].nunique()),
        "n_all_subjects": int(df.loc[df.label == 1, "subject_id"].nunique()),
        "n_normal_subjects": int(df.loc[df.label == 0, "subject_id"].nunique()),
        "features": stats,
        "pair_cosine": {k: {"mean": float(v.mean()), "median": float(np.median(v)), "n_pairs": int(v.size)} for k, v in sims.items()},
    }
    (out / "morphometry_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_cells", "n_subjects", "pair_cosine")}, indent=2))
    print(pd.DataFrame(stats)[["feature", "ALL median", "normal median", "cliffs_delta_patient", "p_patient_level", "p_holm", "eta2_class", "eta2_patient_within_class"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
