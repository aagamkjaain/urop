#!/usr/bin/env bash
# End-to-end reproducibility runner for AgriPlan-India & PCO Framework
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Building leakage-free AgriPlan-India & Tamil Nadu hydro-agronomic panels..."
.venv/bin/python src/build_agriplan_dataset.py

echo "[2/5] Training baselines + PCO ensemble, Split CQR, ablations & Pareto optimizer..."
.venv/bin/python src/train_and_evaluate_pco.py

echo "[3/5] Generating 300-DPI architecture & empirical journal figures..."
.venv/bin/python src/generate_architecture_diagram.py
.venv/bin/python src/generate_paper_figures.py

echo "[4/5] Running automated scientific & leakage verification suite..."
.venv/bin/python tests/test_pco_pipeline.py

echo "[5/5] Building Overleaf IEEE ZIP and Word DOCX submission package..."
.venv/bin/python src/build_submission_package.py

echo "All datasets, models, tests, figures, and manuscript packages verified!"
