#!/usr/bin/env bash
# Full study for the Contrastive Alpha Segregator (CAS) paper.
# 5-fold subject-level CV x 3 seeds per configuration (15 runs each).
# Quick first pass: SEEDS="42" bash scripts/run_contrastive_study.sh
set -euo pipefail
CSV=${CSV:-data/cnmc/split.csv}
ROOT=${ROOT:-data/cnmc}
OUT=${OUT:-runs/cv}
SEEDS=${SEEDS:-"42 43 44"}
ENC=${ENC:-facebook/dinov3-vits16-pretrain-lvd1689m}
COMMON="--csv $CSV --image-root $ROOT --folds 5 --seeds $SEEDS --epochs 15 --patience 5 --amp --workers ${WORKERS:-4}"

# Baselines
python -m src.train_cv $COMMON --model resnet50 --loss ce --sampler random --class-balanced \
  --lr-head 1e-4 --lr-backbone 1e-4 --weight-decay 1e-4 --output-dir $OUT/resnet50
python -m src.train_cv $COMMON --model cas --model-name $ENC --loss ce --fusion cls  --output-dir $OUT/cas-ce-cls
# Ablations
python -m src.train_cv $COMMON --model cas --model-name $ENC --loss ce --fusion alpha --output-dir $OUT/cas-ce-alpha
python -m src.train_cv $COMMON --model cas --model-name $ENC --loss ce+supcon  --fusion alpha --output-dir $OUT/cas-supcon-alpha
python -m src.train_cv $COMMON --model cas --model-name $ENC --loss ce+xsupcon --fusion cls   --output-dir $OUT/cas-xsupcon-cls
# Proposed
python -m src.train_cv $COMMON --model cas --model-name $ENC --loss ce+xsupcon --fusion alpha --output-dir $OUT/cas-xsupcon-alpha

python scripts/summarize_cv.py --runs $OUT --proposed cas-xsupcon-alpha --output research_outputs/cv_summary
