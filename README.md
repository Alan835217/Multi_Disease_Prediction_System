# Clinica — Multi-Disease ML Studio

A Streamlit application and Jupyter learning project that compares supervised classifiers using the five supplied health datasets. **This is an educational prototype, not a medical device or diagnostic tool.**

## Project map
- `app.py` — Streamlit user interface, dataset selection, readable outcome labels, diagnostics, example estimates, and session summary with CSV/JSON export.
- `model_training.py` — the reusable model code: eight classifier definitions, preprocessing pipelines, holdout split, training, and evaluation.
- `notebooks/multi_disease_model_comparison.ipynb` — guided notebook using the shared training module.
- `data/` — supplied CSV datasets.
- `tests/` — lightweight trainer smoke tests.
- `PROJECT_GUIDE.md` — code map and target label notes.

## Class names
Outcomes are rendered with meaningful class names instead of bare 0/1 labels (e.g. `No diabetes` / `Diabetes`, `No heart disease` / `Heart disease`). Breast cancer uses `Benign` / `Malignant`; kidney disease and thyroid recurrence also have descriptive labels. The prediction form bounds numeric inputs to the selected dataset’s observed range, uses dropdowns for low-cardinality coded fields, and rejects known zero-as-missing diabetes measurements. The rules are documented and tested in `model_training.py`.

## Run locally
Python 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`). The app reads CSVs from `data/`; no API keys or external services are required. Prediction summaries (study, model, output label, timestamp, and uncalibrated probability) are held in Streamlit session memory and can be downloaded as CSV/JSON or cleared. Entered feature values are not included in the history or written to disk. Streamlit does not guarantee an immediate reset at the instant a browser tab closes; users can clear the session history explicitly.

## Deploy on Streamlit Community Cloud
1. Put this project in a GitHub repository, keeping `app.py`, `model_training.py`, `requirements.txt`, `.streamlit/config.toml`, and `data/` at the repository root.
2. Create a Streamlit Community Cloud app pointed to that repository and set the main file to `app.py`.
3. Deploy. No secrets or environment variables are required for the current application.

The included `Dockerfile` is an alternative portable deployment option:

```bash
docker build -t clinica-ml .
docker run --rm -p 8501:8501 clinica-ml
```

Then open `http://localhost:8501`. The container includes a health check and runs as a non-root user.

## Jupyter notebook
Install notebook tools and launch from this project folder so relative dataset paths resolve:

```bash
python -m pip install -r requirements-dev.txt
jupyter notebook notebooks/multi_disease_model_comparison.ipynb
```

## Test before deployment

```bash
python -m pip install -r requirements-dev.txt
pytest -q
python -m py_compile app.py model_training.py
```

## Method and limitations
Eight supervised classifiers are compared: Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, Support Vector Machine, and Gaussian Naive Bayes. The preprocessing pipeline uses median/mode imputation, scaling, and one-hot encoding. These transformations are fitted only on the training partition. Metrics come from a configurable holdout split; selecting models repeatedly against the same holdout can overfit it.

The source datasets may be small, biased, processed, or unlike real-world clinical data. Metrics do not establish clinical utility, fairness, calibration, or external validity. Model probabilities are not calibrated individual risks. Do not use results to diagnose, treat, triage, or make care decisions; consult a qualified healthcare professional. Robust clinical research would need independent external validation, subgroup and calibration analysis, and appropriate clinical governance.
