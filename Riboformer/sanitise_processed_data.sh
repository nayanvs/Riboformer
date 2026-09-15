#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status
set -e

# Default data directory if no argument is passed
DEFAULT_DATA_DIR="/lustre/home/nayan/Riboformer/datasets/marmo_trascripts/"

# Get data_dir from the first argument, or use default
DATA_DIR="${1:-$DEFAULT_DATA_DIR}"

# 1. Environment Activation (Moved up so it only runs once)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate riboformer

# Prevent loop from running if no subdirectories exist
shopt -s nullglob

# Loop over every immediate subdirectory in DATA_DIR
for SUBDIR in "${DATA_DIR}"/*/; do
    echo "=========================================="
    echo " Processing Directory: ${SUBDIR}"
    echo "=========================================="

    # 2. Inspection Step
    python -c "
import numpy as np, os, sys

data_dir = sys.argv[1]

for fname in ['xc.txt', 'yc.txt', 'zc.txt']:
    fpath = os.path.join(data_dir, fname)
    if not os.path.exists(fpath):
        print(f'File missing: {fname}')
        continue

    print(f'--- Inspecting {fname} ---')
    with open(fpath, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    if not lines:
        print(f'{fname} is empty.\n')
        continue

    print(f'Total non-empty lines: {len(lines)}')
    print(f'Sample line 1: {lines[0][:80]}...')

    # Check for NaN / Inf text
    nan_count = sum(1 for l in lines if 'nan' in l.lower())
    inf_count = sum(1 for l in lines if 'inf' in l.lower())
    print(f'Literal \"nan\" string occurrences: {nan_count}')
    print(f'Literal \"inf\" string occurrences: {inf_count}\n')
" "$SUBDIR"

    # 3. Sanitization Step
    python -c "
import os, sys

data_dir = sys.argv[1]

for fname in ['xc.txt', 'yc.txt']:
    fpath = os.path.join(data_dir, fname)
    
    if not os.path.exists(fpath):
        print(f'Skipping sanitization, file missing: {fname}')
        continue

    print(f'Cleaning {fname}...')

    # Read and replace nan/inf strings
    cleaned_lines = []
    with open(fpath, 'r') as f:
        for line in f:
            line_clean = line.replace('nan', '0.0').replace('NaN', '0.0').replace('inf', '0.0').replace('Inf', '0.0')
            cleaned_lines.append(line_clean)

    # Write back clean file
    with open(fpath, 'w') as f:
        f.writelines(cleaned_lines)

    print(f'Successfully sanitized {fname}!')
" "$SUBDIR"

done
