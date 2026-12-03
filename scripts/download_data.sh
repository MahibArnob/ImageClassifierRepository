#!/usr/bin/env bash
# Download and unpack Imagenette (320 px version, about 326 MB) into data/imagenette2-320.
# Usage: bash scripts/download_data.sh [target_folder]     (default: data)
set -euo pipefail

DEST="${1:-data}"
URL="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

mkdir -p "$DEST"
if [ -d "$DEST/imagenette2-320/train" ] && [ -d "$DEST/imagenette2-320/val" ]; then
  echo "Imagenette is already in $DEST/imagenette2-320"
else
  echo "Downloading $URL"
  curl -L --fail --retry 3 -o "$DEST/imagenette2-320.tgz" "$URL"
  tar xzf "$DEST/imagenette2-320.tgz" -C "$DEST"
  rm "$DEST/imagenette2-320.tgz"
fi

# Sanity check: the proposal expects 9,469 training and 3,925 validation images.
n_train=$(find "$DEST/imagenette2-320/train" -type f | wc -l)
n_val=$(find "$DEST/imagenette2-320/val" -type f | wc -l)
echo "train images: $n_train (expected 9469), val images: $n_val (expected 3925)"
if [ "$n_train" != "9469" ] || [ "$n_val" != "3925" ]; then
  echo "WARNING: the counts differ from the proposal. Check the download before you run anything."
fi
