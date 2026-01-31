#!/usr/bin/env bash
set -e
for split in splits/*.json; do
    echo ">>> Running $(basename $split)"
    python train_lovo.py "$split"
done
echo "All splits finished."