#!/usr/bin/env bash
# Download the SureChEMBL prior checkpoints (gitignored; ~16.7 MB each).
# Run from this directory: bash download_checkpoints.sh
set -euo pipefail

BASE="https://raw.githubusercontent.com/maxime-langevin/scaffold-constrained-generation/master/data/DistributionLearningBenchmark"

for ckpt in Prior_trained_on_surechembl.ckpt Prior_sureChEMBL_randomized_test_scaffold.ckpt; do
    echo "Downloading ${ckpt} ..."
    curl -fL "${BASE}/${ckpt}" -o "$(dirname "$0")/${ckpt}"
done

echo "Done. These .ckpt files are gitignored; vocab_Br_Cl.txt is already committed."
