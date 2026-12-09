# AI Hiring Bias Audit
**Prepared by: Jiya Verma**

An educational end-to-end project that trains a hiring classifier, audits group fairness, applies a reweighing mitigation strategy, and explains model behaviour.

> **Attribution:** This is an independently prepared adaptation based on the project concept and workflow described in the public repository by Khyati Jain: https://github.com/khyatijain0207/AI-Hiring-Bias-Audit . The original repository and its author are not represented as this project's author. Review and understand the code before submitting or publishing it.

## Features
- Synthetic recruitment dataset generator (works without downloading a dataset)
- Data exploration and preprocessing
- Logistic Regression hiring classifier
- Demographic parity difference and disparate impact
- Equal opportunity difference and average odds difference
- Reweighing mitigation using sample weights
- Before/after fairness comparison
- SHAP explanations (optional; graceful fallback if unavailable)
- Charts and CSV outputs

## Quick start
Python 3.10–3.11 recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python src/bias_audit.py
```

The script creates a synthetic dataset if `data/recruitment_data.csv` is absent. To use your own dataset, provide a CSV with columns:
`age`, `gender`, `education`, `experience_years`, `skills_score`, `interview_score`, `hiring_decision`.
For `gender`, the default privileged group is `Male`; hiring decision should be 0/1.

## Notebook
Open `bias_audit.ipynb` in Jupyter or Google Colab and run all cells. The notebook uses the same self-contained workflow.

## Outputs
Generated under `outputs/`:
- `fairness_metrics.csv`
- `hiring_bias_comparison.png`
- `feature_importance.png`
- `shap_summary.png` when SHAP is installed and supported

## Important limitations
This is a classroom demonstration using synthetic data by default. Fairness metrics depend on dataset composition, label quality, thresholds, and protected-group definitions. Reweighing may improve one metric while worsening another. This tool must not be used to make real hiring decisions.
