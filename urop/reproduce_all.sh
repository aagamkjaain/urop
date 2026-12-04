#!/usr/bin/env bash
# End-to-end reproducibility runner for AgriPlan-India & PCO Framework
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Building leakage-free AgriPlan-India & Tamil Nadu hydro-agronomic panels..."
.venv/bin/python src/build_agriplan_dataset.py

echo "[2/6] Training baselines + PCO ensemble, Split CQR, ablations & Pareto optimizer..."
.venv/bin/python src/train_and_evaluate_pco.py

echo "[3/6] Computing location-clustered paired policy CIs, stress strata & loss tails..."
.venv/bin/python src/policy_replay_analysis.py

echo "[4/6] Generating 300-DPI architecture & empirical journal figures..."
.venv/bin/python src/generate_architecture_diagram.py
.venv/bin/python src/generate_paper_figures.py

echo "[5/6] Building Overleaf IEEE ZIP and Word DOCX submission package..."
.venv/bin/python src/build_submission_package.py

echo "[6/6] Running automated scientific & leakage verification suite..."
.venv/bin/python tests/test_pco_pipeline.py

echo "All datasets, models, tests, figures, and manuscript packages verified!"
