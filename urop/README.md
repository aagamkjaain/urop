# AgriPlan-India: Predict–Conformalize–Optimize (PCO) Crop Planning Codebase

Complete, reproducible research codebase and manuscript built strictly according to `Executive Summary.pdf` to address all five Indian crop-planning research gaps (SDG 2 & SDG 13).

## Repository Structure

```text
urop/
├── data/
│   ├── raw/                        # Real Ministry of Agriculture APY, State Fert/Yield, NASA POWER (1997-2023)
│   └── processed/                  # Unified leakage-free panels:
│       ├── agriplan_india_panel.csv      (7,280 rows | 19 states | 15 crops | 1997-2020)
│       └── agriplan_tamilnadu_panel.csv  (5,806 rows | 30 districts | 6 agro-zones | 1997-2013)
├── src/
│   ├── acquire_real_data.py        # Downloads real Indian APY + NASA POWER Agroclimatology & GWETROOT
│   ├── build_agriplan_dataset.py   # FAO-56 ET0, VPD, causal SPI/warming trends, CGWB water & SHC fusion
│   ├── train_and_evaluate_pco.py   # Runs all 5 experiments: Leakage Audit, Complexity Ladder, Ablation, CQR, Pareto
│   ├── generate_paper_figures.py   # Generates 6 publication-ready 300-DPI figures
│   └── recommend_crops_cli.py      # Live CLI inference with 90% conformal bounds & counterfactual explanations
├── models/
│   ├── pco_national_model.joblib   # Trained All-India PCO Stacked Ensemble + Split CQR calibrator
│   └── pco_tamilnadu_model.joblib  # Trained Tamil Nadu District PCO Stacked Ensemble + Split CQR calibrator
├── results/
│   ├── experiment_metrics.json     # Full metrics, 95% bootstrap CIs, counterfactuals, and feature importances
│   ├── table_model_comparison.csv  # Complexity ladder table (All-India & Tamil Nadu)
│   ├── table_feature_ablation.csv  # 5-stage hydro-climatic & water ablation table
│   └── table_tn_spatial_cv.csv     # Tamil Nadu Leave-Agro-Climatic-Zone-Out results
├── figures/                        # 6 publication-ready 300-DPI PNG figures for the paper
└── Research_Paper_Manuscript.md    # Complete publication-ready IEEE/Elsevier manuscript draft
```

## Quick Reproduction Commands

```bash
# 1. Rebuild unified datasets from raw files
.venv/bin/python src/build_agriplan_dataset.py

# 2. Train all baselines + PCO models and reproduce all 5 experimental tables
.venv/bin/python src/train_and_evaluate_pco.py

# 3. Regenerate all 6 300-DPI figures
.venv/bin/python src/generate_paper_figures.py

# 4. Run live pre-sowing Pareto + Conformal crop recommendation & counterfactual explanation
.venv/bin/python src/recommend_crops_cli.py --scale tamilnadu --location DHARMAPURI --season Kharif --scenario drought
.venv/bin/python src/recommend_crops_cli.py --scale national --location Punjab --season Kharif --scenario drought

# 5. Launch the Interactive Streamlit Dashboard for UROP Faculty Review
.venv/bin/streamlit run app.py

# 6. Rebuild Submission-Ready IEEE PDF, Overleaf LaTeX ZIP, and Word DOCX
.venv/bin/python src/build_submission_package.py
```
