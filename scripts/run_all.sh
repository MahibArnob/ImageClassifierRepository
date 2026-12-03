#!/usr/bin/env bash
# The whole experiment: download, fine-tuning runs, scoring, analysis.
# A finished run is skipped unless --force or FORCE=true is passed.
#
#   bash scripts/run_all.sh
#   bash scripts/run_all.sh --force                        # force retrain and rescore everything
#   FORCE=true bash scripts/run_all.sh                    # same via env var
#   ARCHS="resnet18 mobilenet_v2" bash scripts/run_all.sh  # evaluate multiple architectures
#   OPTIMIZER="adamw" bash scripts/run_all.sh              # use AdamW
#   WARMUP="1" bash scripts/run_all.sh                     # 1 epoch linear warmup
#   WORKERS=4 bash scripts/run_all.sh                     # more data-loading workers
#   SEEDS="0 1" bash scripts/run_all.sh                   # fewer seeds
set -euo pipefail

DATA="${DATA:-data/imagenette2-320}"
ARCHS="${ARCHS:-resnet18}"
SEEDS="${SEEDS:-0 1 2}"
LRS="${LRS:-0.003 0.01 0.03}"
EPOCHS="${EPOCHS:-5}"
WORKERS="${WORKERS:-2}"
OPTIMIZER="${OPTIMIZER:-sgd}"
WARMUP="${WARMUP:-0}"
DETERMINISTIC="${DETERMINISTIC:-false}"
COLOR_JITTER="${COLOR_JITTER:-false}"
TRAIN_CODECS="${TRAIN_CODECS:-jpeg webp avif}"
FORCE="${FORCE:-false}"

bash scripts/download_data.sh data

FORCE_FLAG=""
for arg in "$@"; do
  if [ "$arg" = "--force" ]; then
    FORCE_FLAG="--force"
  fi
done
if [ "$FORCE" = "true" ]; then
  FORCE_FLAG="--force"
fi

EXTRA_FLAGS=""
if [ "$DETERMINISTIC" = "true" ]; then
  EXTRA_FLAGS="$EXTRA_FLAGS --deterministic"
fi
if [ "$COLOR_JITTER" = "true" ]; then
  EXTRA_FLAGS="$EXTRA_FLAGS --color-jitter"
fi

for arch in $ARCHS; do
  for setup in clean comp_aug; do
    for lr in $LRS; do
      for seed in $SEEDS; do
        python -m src.train --data "$DATA" --arch "$arch" --setup "$setup" --lr "$lr" --seed "$seed" \
          --epochs "$EPOCHS" --workers "$WORKERS" --optimizer "$OPTIMIZER" \
          --warmup-epochs "$WARMUP" --codecs $TRAIN_CODECS $EXTRA_FLAGS $FORCE_FLAG
      done
    done
  done
done

python -m src.score --data "$DATA" --workers "$WORKERS" $FORCE_FLAG
python -m src.analyze --data "$DATA"
