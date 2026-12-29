#!/usr/bin/env bash
set -euo pipefail

DEST="/Volumes/1T ssd/models/worldverse-ar-mlx"
BASE_URL="https://www.modelscope.cn/models/Yuppie1204/WorldVerse-AR/resolve/master"
mkdir -p "$DEST"

# Strictly 1 shard at a time + --disk-cache=128M + inorder writes to avoid fskit exFAT reset!
for i in 1 2 3 4 5 6 7; do
  NAME=$(printf "diffusion_pytorch_model-%05d-of-00007.safetensors" "$i")
  echo "[modelscope-seq] Resuming/downloading $NAME ..."
  aria2c \
    -x 8 -s 8 -k 32M \
    --disk-cache=128M \
    --file-allocation=none \
    --stream-piece-selector=inorder \
    --continue=true \
    --auto-file-renaming=false \
    --allow-overwrite=false \
    --summary-interval=20 \
    --max-tries=15 --retry-wait=5 \
    -d "$DEST" -o "$NAME" \
    "$BASE_URL/$NAME"
  echo "[modelscope-seq] Finished $NAME"
done
echo "[modelscope-seq] ALL 7 SHARDS COMPLETE."
ls -lh "$DEST"/diffusion_pytorch_model-*-of-00007.safetensors
