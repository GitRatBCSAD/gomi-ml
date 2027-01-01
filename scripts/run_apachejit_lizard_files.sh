#!/usr/bin/env bash
# Generate apachejit_{train,test}_lizard_files.csv into ../gomi-datasets/jit/apachejit/.
# Usage (from anywhere): bash gomi-ml/scripts/run_apachejit_lizard_files.sh
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python scripts/extract_apache_lizard.py --workers "${WORKERS:-$(nproc)}"
mv dataset/apachejit_train_lizard_files.csv dataset/apachejit_test_lizard_files.csv ../gomi-datasets/jit/apachejit/
rm -rf dataset/.clones/apache

ls -l ../gomi-datasets/jit/apachejit/*_lizard_files.csv
