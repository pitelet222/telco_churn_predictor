# Running the project after the `improve/ds-review` changes

The model has **already been retrained** with the new pipeline (bundle `20261130.122746`, made with `dvc repro`).
Run these steps only to reproduce it, or to retrain after you change something.
Use the `.venv` venv (Python 3.11) and run everything from the project root (`telco_churn_predictor/`).

## 1. Retrain

```powershell
.venv\Scripts\dvc.exe repro
```

or, without DVC:

```powershell
.venv\Scripts\python.exe -m src.prepare
```

```powershell
.venv\Scripts\python.exe -m src.train
```

- All parameters live in `params.yaml`: seed, split, FN/FP costs, CV and models.
- The decision threshold is chosen on **out-of-fold** predictions from the train split and saved in
  `models/model_metadata.json`. It is no longer hard-coded in `config.py` or `.env`.
- Tuning (slow, optional): `.venv\Scripts\python.exe -m src.tune`. Tuned parameters are only
  adopted if they beat the defaults by more than 1 SE.
- MLflow (optional): runs are logged to `mlruns/`. To view them: `.venv\Scripts\mlflow.exe ui --backend-store-uri mlruns`.

## 2. Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

This takes about 10 minutes, because one parity test checks all 7,043 rows one by one.
When the branch was closed, every test passed.

**SHAP:** Windows Application Control blocks shap's DLL on this machine. Locally, the service falls back
to manual risk factors, so the tests still pass. To exercise real SHAP, use Docker:

```powershell
docker run --rm -v "${PWD}:/app" -w /app python:3.11-slim bash -c "pip install -q -r requirements.txt && python -m pytest -q tests/test_churn_service.py tests/test_api.py"
```

## 3. API

```powershell
docker compose up --build
```

Then open http://localhost:8000/docs. `/health` and the predictions now include `model_version` and `decision_threshold`.

## 4. Things left for you

- Update the metrics tables in `README.md` (around lines 191 and 277; they still show ROC-AUC 0.8470) with the
  values from `models/model_metadata.json`. Current values are test ROC-AUC 0.848, PR-AUC 0.662, recall 0.888 and
  precision 0.464 at threshold 0.18, which is now chosen on OOF rather than on test.
- Not done: the final acceptance review.
