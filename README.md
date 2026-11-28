<<<<<<< HEAD
# Subject-level leukemia classification

This project provides a reproducible starting point for C-NMC 2019 B-ALL
classification:

* subject-level train/validation/test splitting to prevent patient leakage;
* a ResNet-50 baseline;
* a Hugging Face vision-encoder path for DINO/DINOv3-compatible checkpoints;
* learned attention pooling over patch tokens;
* sensitivity, specificity, F1, ROC-AUC, PR-AUC, and a confusion matrix.
* validation-only threshold selection for the final test report.
* expected calibration error and subject-clustered bootstrap utilities.

The code is a research scaffold, not a clinical diagnostic system.

## DINOv3 ViT-S/16 segmentation decoder

`src.segmentation.DinoV3ViTS16Segmenter` attaches a dense decoder to the
normalized DINOv3 patch tokens. It is intended for full-field blood-smear
images: the patch grid is mixed with convolutional layers and resized to the
input field, producing one-channel logits by default (or `num_classes`
channels). Use image dimensions divisible by 16 where possible.

This repository contains classification labels, not cell-level pixel
annotations. The decoder is therefore an architecture/smoke-test path only;
do not train, tune, or report segmentation quality without independently
reviewed pixel masks. No masks are generated from the classification labels.

## Full-field ALL-IDB1 workflow

ALL-IDB1 is the recommended full-smear dataset for this project. Its official
release provides full-field images with `.xyc` blast centroids, not complete
blast pixel masks. Access is requested from the dataset provider; place the
approved files under `data/all_idb1/`. After extracting the image/annotation
pairs, prepare explicit weak targets with:

```bash
python scripts/prepare_all_idb1.py \
  --input-root data/all_idb1 \
  --output-root data/all_idb1_prepared \
  --radius 12
```

The generated targets are centroid-derived disks. They are suitable for a
clearly labeled weakly supervised localization experiment, not a claim of
expert pixel-wise segmentation. The notebook displays the full smear and
centroid overlay when `data/all_idb1/` is present.

### Browser demo and presentation slides

Open [demo_web/index.html](demo_web/index.html) through a local static server
to upload images and draw candidate boxes in the browser:

```bash
python -m http.server 8000
# open http://localhost:8000/demo_web/
```

The demo also has a **Load sample images** button. It reports candidate
density as a qualitative lower/higher comparison only; it is not a trained
leukemia detector or a clinical decision rule.

Generate slide images under `slides/` with:

```bash
python scripts/make_slides.py
```

### Create a demo video

The repository includes a presentation-friendly A-to-B video for the demo
images. It shows each input smear on the left and progressively draws the
candidate bounds on the right:

```bash
python scripts/make_demo_video.py \
  --input-root data/all_idb1_demo \
  --output research_outputs/full_smear_qualitative/demo.mp4
```

The video uses the same purple-stain connected-component heuristic as the
qualitative overlay. The red boxes are candidate regions for visual
inspection, not trained leukemia detections, segmentation masks, or clinical
predictions. `ffmpeg` must be installed and available on `PATH`.

## Hybrid ResNet + diffusion-conditioned baseline

`src.models.HybridResNetDiffusionClassifier` is an ablation model inspired by
the supplied research protocol. It encodes a clean image and a forward-
diffused noisy view with a shared ResNet, then fuses both representations with
a timestep embedding. It is a discriminative robustness baseline, not a
generative diffusion model and not a substitute for the proposed
cell/nucleus morphology branches.

The 15-epoch raw C-NMC run is stored under
`runs/hybrid-resnet-diffusion-raw-15epochs/`. Since C-NMC contains cropped
cells, its metrics must not be described as full-smear evaluation.

## Dataset layout

The loader accepts either class directories:

```text
data/cnmc/
├── train/
│   ├── benign/
│   └── malignant/
└── test/
    ├── benign/
    └── malignant/
```

or one image directory plus a CSV:

```csv
image,label,subject_id
images/a.png,0,subject-001
images/b.png,1,subject-001
images/c.png,0,subject-002
```

For C-NMC, use the official subject/fold assignments where available. If the
CSV has no `subject_id`, the script derives a conservative subject key from
the filename and warns that this must be checked against the source metadata.

## Setup (Linux, macOS, or Windows)

```bash
cd cas
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process
Bypass` in that terminal, or skip activation and call
`.venv\Scripts\python.exe` directly.

The training entry points default to `--device auto`: they use CUDA when
available and otherwise run on CPU. Windows DataLoader workers default to zero
in the cross-platform study launcher to avoid multiprocessing startup issues.

For the browser demonstration, double-click
[run_demo_windows.bat](run_demo_windows.bat), or run the commands above
manually. This launcher creates `.venv_win`, installs the requirements, starts a
local HTTP server, and opens the demo page.

## Generate a subject-level split

The quickest download route is the Hugging Face mirror:

```bash
python scripts/convert_hf_cnmc.py --output-root data/cnmc
```

It downloads `dwb2023/cnmc-leukemia-2019`, writes images to
`data/cnmc/images/`, and preserves `subject_id` in `data/cnmc/labels.csv`.
The official TCIA download is preferred for final reporting; verify the
mirror against the original dataset citation.

If your downloaded data is arranged in class directories, index it first:

```bash
python scripts/index_dataset.py \
  --root data/cnmc/train \
  --output data/cnmc/labels.csv
```

Then generate the subject-level split:

```bash
python scripts/make_split.py \
  --csv data/cnmc/labels.csv \
  --output data/cnmc/split.csv \
  --val-size 0.15 \
  --test-size 0.15
```

The split is stratified by subject label when possible. Review the generated
CSV before training. The loader rejects subjects with inconsistent labels,
because silently assigning such a subject to one class would invalidate a
patient-level evaluation.

## Segmentation metadata (no masks assumed)

The current mirror contains 450x450 cell crops, not whole-smear/full-field
images or segmentation annotations. Create an auditable schema without
inventing masks with:

```bash
python scripts/prepare_segmentation_metadata.py \
  --csv data/cnmc/labels.csv \
  --image-root data/cnmc \
  --output data/cnmc/segmentation_metadata.csv \
  --image-scope cell_crop
```

The output records `image_scope`, dimensions, a nullable `mask_path`, and
`mask_status=not_provided`. Use `--image-scope full_field` only after the
source provider confirms that the input images are whole-smear fields. A
separate annotation source and a patient-level split must be obtained before
training a segmentation model.

## Train a ResNet baseline

```bash
python -m src.train \
  --csv data/cnmc/split.csv \
  --image-root data/cnmc \
  --model resnet50 \
  --output-dir runs/resnet50
```

Training selects the classification threshold from validation predictions only
and reports both validation and test metrics in `history.json`. For a
sensitivity-constrained operating point, pass for example:

```bash
python -m src.train \
  --csv data/cnmc/split.csv \
  --image-root data/cnmc \
  --model resnet50 \
  --minimum-sensitivity 0.95 \
  --output-dir runs/resnet50-sensitivity
```

The reported test metrics are still internal evaluation. Publication claims
require independent external validation, confidence intervals (preferably
clustered or bootstrapped by subject), calibration analysis, and an explicit
description of the dataset license and original TCIA citation.

`scripts/run_contrastive_study.py` is the cross-platform replacement for the
Linux-only shell launcher. For a small Windows smoke run:

```powershell
python scripts/run_contrastive_study.py --stage compact --device cpu --seeds 42 --folds 2 --epochs 1
```

`src.metrics.subject_bootstrap_metrics` provides percentile confidence
intervals by resampling subjects rather than individual cell crops. Use it only
when the evaluation code retains the subject ID for every prediction.
`expected_calibration_error` reports a compact calibration summary; reliability
plots and calibration-set selection should still be included in a manuscript.

## Train a DINO-style encoder with patch attention

Pass the exact checkpoint supported by your installed `transformers` version.
For a Hugging Face DINOv3 checkpoint, use its published identifier or a local
directory.  The loader also accepts the Meta-released, access-controlled `.pth`
checkpoint directly; in that case `--dinov3-arch` must match the downloaded
backbone (for example `vitb16`):

```bash
python -m src.train \
  --csv data/cnmc/split.csv \
  --image-root data/cnmc \
  --model dino \
  --model-name YOUR_DINOV3_CHECKPOINT \
  --dinov3-arch vitb16 \
  --attention-pooling \
  --freeze-backbone \
  --output-dir runs/dinov3-attention
```

The `.pth` path is loaded through the bundled official DINOv3 implementation,
so it does not depend on a Transformers version that knows about DINOv3.
`--freeze-backbone` is the linear/attention baseline; remove it for fine-tuning
after the pipeline is verified. Patch attention uses the official
`x_norm_patchtokens` output and the default head uses its normalized class
token, including the storage-token layout used by DINOv3.

## Planned experiment order

1. `resnet50`
2. DINO/DINOv3 with a frozen encoder and linear head
3. DINO/DINOv3 with fine-tuning
4. DINO/DINOv3 with `--attention-pooling`
5. Add SAM-derived morphology features only after segmentation quality has
   been manually checked.

## Data and medical limitations

Keep all cells from one patient in only one split. Report sensitivity and
specificity in addition to accuracy. C-NMC is a research dataset; results
require external validation and must not be presented as clinical diagnosis.

## Publication-readiness status

Completed in this repository:

* subject-level split integrity and inconsistent-label checks;
* validation-only threshold selection in the training path;
* sensitivity-constrained operating-point support;
* subject-clustered bootstrap confidence-interval utility;
* expected calibration error utility;
* segmentation smoke tests that do not claim mask quality.

Not completed by the stored runs or available data:

* the existing checkpoint histories were generated before validation-only
  threshold reporting was added and must be rerun;
* no independent `data/all_idb1/` release is present; the checked-in
  ALL-IDB1 files are demo images with qualitative overlays only;
* no expert pixel masks are present, so segmentation metrics cannot be
  reported;
* no pathology-expert error review or clinical reader study is included;
* one seed and one internal C-NMC split are not a substitute for
  multi-seed/fold analysis.

Therefore, this repository is a reproducible research implementation, not a
completed clinical validation study. A manuscript must label any internal
metrics as internal, rerun models with the current evaluation path, retain
subject IDs alongside predictions for confidence intervals, and add
independent validation before making generalization or clinical claims.

## Contrastive Alpha Segregator (CAS) and subject-level cross-validation

`src/train_cv.py` is the training entry point for the paper. It replaces the
single fixed split with 5-fold StratifiedGroupKFold over subjects (every
subject tested exactly once) and saves config, predictions, embeddings and
metrics for every fold x seed.

* `src/models.py::ContrastiveAlphaSegregator` - DINOv3 ViT-S/16 (last 4 blocks
  trainable), attention pooling over patch tokens (register tokens excluded),
  a per-image alpha gate that mixes CLS and pooled-patch features, a linear
  classifier and a 128-d projection head.
* `src/contrastive.py` - cross-subject supervised contrastive loss (positives
  = same class, different subject; same-subject pairs masked out) and a
  subject-balanced P x K batch sampler.
* `src/augment.py` - full-rotation, flip and HED stain-jitter augmentation.
* `src/embedding_metrics.py` - contrastive-differentiation measures:
  class vs subject silhouette, cross-subject kNN, subject-probe accuracy,
  Fisher ratio.
* `src/metrics.py` - class-stratified subject bootstrap CIs, patient-level
  metrics, balanced accuracy.
* `scripts/run_contrastive_study.sh` - all baselines, ablations and the
  proposed model; `scripts/summarize_cv.py` builds the paper tables/figures.

Hybrid model fix: evaluation now averages logits over noisy views on a fixed
timestep grid (`eval_views=4`), matching training.

```bash
pip install -r requirements.txt
python -m pytest -q                      # 15 tests
SEEDS="42" bash scripts/run_contrastive_study.sh   # quick pass, 1 seed
bash scripts/run_contrastive_study.sh              # full study, 3 seeds
```
