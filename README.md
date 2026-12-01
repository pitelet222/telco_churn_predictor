# 🛡️ Telco Customer Churn Prediction & AI Retention Chatbot

An end-to-end data science project that predicts customer churn for a telecommunications company and uses **Generative AI** to recommend personalised retention strategies in real time.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.129.0-009688)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-green)
![Tests](https://img.shields.io/badge/Tests-172%20passed-brightgreen)
![CI](https://img.shields.io/github/actions/workflow/status/pitelet222/telco_churn_predictor/ci.yml?label=CI)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Data Pipeline](#data-pipeline)
- [Model Performance](#model-performance)
- [GenAI Integration – ChurnGuard AI](#genai-integration--churnguard-ai)
- [REST API](#rest-api)
- [Testing](#testing)
- [CI/CD](#cicd)
- [Data & Model Versioning, Experiment Tracking](#data--model-versioning-experiment-tracking)
- [Installation & Setup](#installation--setup)
- [Configuration](#configuration)
- [Docker](#docker)
- [Usage](#usage)
- [Technologies Used](#technologies-used)

---

## Project Overview

### Business Problem
Customer churn is one of the most critical challenges for telecom companies. Bain & Company estimate that acquiring a new customer costs **5-25x more** than retaining an existing one — this project uses the conservative low end of that range (5x) to tune the classification threshold. This project builds a machine learning pipeline to:

1. **Predict** which customers are likely to churn
2. **Identify** the key risk factors driving churn
3. **Recommend** personalised retention strategies via an AI-powered chatbot

### Dataset
- **Source**: Telco Customer Churn dataset (7,043 customer records)
- **Target**: `Churn` (binary – Yes/No)
- **Features**: 19 original features covering demographics, account info, and subscribed services

---

## Key Findings

### EDA Insights

| Finding | Detail |
|---|---|
| Overall churn rate | ~26.5% of customers churned |
| Fiber optic churn | **41.89%** – highest among internet service types |
| Electronic check | **45.29%** churn rate – highest payment method |
| Two-year contracts | Only **2.83%** churn – strongest loyalty indicator |
| No internet service | **7.40%** churn – lowest risk segment |
| Paperless billing | **33.57%** churn – counterintuitively high |

### Critical Risk Factors (from correlation analysis)
1. Month-to-month contracts (no long-term commitment)
2. Fiber optic internet (price/quality mismatch)
3. Electronic check payment (less engagement)
4. Short tenure (< 12 months)
5. High monthly charges (> $70)
6. No tech support or online security add-ons

---

## Project Structure

```
telco-churn-prediction/
├── app/                          # GenAI Chatbot Application
│   ├── app.py                    # Streamlit UI (sidebar form + chat)
│   ├── churn_service.py          # ML inference service (model loading + prediction)
│   └── llm_client.py             # OpenAI GPT integration (sync + async)
│
├── api/                          # REST API (FastAPI)
│   ├── main.py                   # App assembly (CORS, auth middleware, routers)
│   ├── schemas.py                # Pydantic request/response models
│   └── routers/
│       ├── health.py             # GET /health, GET /model/metadata
│       ├── predict.py            # POST /predict
│       └── advice.py             # POST /advice (async)
│
├── data/
│   ├── raw/                      # Original dataset
│   ├── processed/                # Cleaned & feature-engineered dataset
│   └── tableau/                  # Tableau-ready export
│
├── models/                       # Trained model artifacts
│   ├── model_bundle.joblib       # Versioned bundle: LR (scaler+clf), GB, CatBoost pipelines,
│   │                             #   feature names, threshold, risk bands, calibration,
│   │                             #   SHAP background, lineage (model_version, git/data SHA, libs)
│   └── model_metadata.json       # Human-readable sidecar: metrics, decisions & the same lineage
│
├── notebooks/
│   ├── 01_data_understanding.ipynb   # Initial data exploration
│   ├── 02_data_cleaning.ipynb        # Cleaning + feature engineering
│   ├── 03_eda.ipynb                  # Exploratory data analysis + visualizations
│   └── 04_modeling.ipynb             # Model training, evaluation & selection
│
├── src/                          # Source modules
│   ├── data_preprocessing.py     # Shared raw -> feature transform (training + API)
│   ├── prepare.py                # python -m src.prepare: raw CSV -> processed CSV
│   ├── params.py                 # Loads params.yaml (defaults from config.py)
│   ├── tracking.py               # Optional MLflow runs (local mlruns/) + Optuna trial callback
│   ├── train.py                  # python -m src.train (DVC stage "train")
│   ├── tune.py                   # python -m src.tune (Optuna, on demand)
│   └── evaluate.py
│
├── scripts/
│   └── export_tableau_data.py    # Export cleaned data for Tableau dashboards
│
├── tests/                        # Test suite (172 tests)
│   ├── conftest.py               # Shared fixtures (customer profiles)
│   ├── test_api.py               # API endpoint tests (40 tests)
│   ├── test_churn_service.py     # Core prediction tests
│   ├── test_config.py            # Configuration tests
│   ├── test_evaluate.py          # Evaluation utils tests
│   ├── test_log_config.py        # Logging tests
│   └── test_train.py             # Training pipeline tests
│
├── .github/workflows/ci.yml     # CI: ruff, unit tests, training smoke, API-only, docker smoke
├── params.yaml                   # Training parameters (seed, split, costs, CV, model defaults)
├── dvc.yaml / dvc.lock           # DVC pipeline prepare -> train and its recorded hashes
├── pyproject.toml                # Package metadata & editable install config
├── config.py                     # Centralized settings (Pydantic BaseSettings)
├── log_config.py                 # Rotating file + console logging
├── Dockerfile                    # Multi-stage production image (API)
├── docker-compose.yml            # One-command API deployment
├── requirements.txt              # Full dependencies (ML + app + API)
├── requirements-api.txt          # API-only dependencies (lighter image)
├── requirements-dev.txt          # requirements.txt + ruff
├── reports/figures/              # Saved plots and visualizations
├── .env.example                  # Environment variable template
└── README.md
```

---

## Data Pipeline

Rebuild the processed dataset from the raw CSV with `python -m src.prepare`.
The transform lives in `src/data_preprocessing.py` and is the same function the
API uses to encode each request, so training and serving features cannot drift.
`tests/test_data_preprocessing.py` checks that it reproduces
`data/processed/telco_churn_cleaned.csv` for every raw row.

### 1. Data Cleaning (`02_data_cleaning.ipynb`, now `src/prepare.py`)
- Converted `TotalCharges` from string to numeric
- Handled 11 missing values (new customers with `tenure=0` → filled with 0)
- Removed duplicate rows
- Detected outliers via IQR method (kept as valid extreme behaviors)

### 2. Encoding Strategy
| Type | Columns | Method |
|---|---|---|
| Binary (Yes/No) | Partner, Dependents, PhoneService, PaperlessBilling | Yes=1, No=0 |
| Multi-category services | OnlineSecurity, TechSupport, StreamingTV, etc. | One-hot encoding (3 categories preserved) |
| Gender | Female/Male | Binary (0/1) |
| Categorical | InternetService, Contract, PaymentMethod | One-hot with `drop_first=True` |

### 3. Feature Engineering
| Feature | Formula | Purpose |
|---|---|---|
| `AvgMonthlyCharges` | TotalCharges / tenure | Average spending behavior |
| `TenureGroup` | Right-closed bins (0,12], (12,24], (24,48], (48,72] → 0-1yr (incl. tenure 0), 1-2yr, 2-4yr, 4-6yr | Capture non-linear tenure effects |
| `TotalServices` | Count of the 7 add-on services (MultipleLines + 6 internet add-ons; PhoneService not counted) | Customer engagement indicator |

### 4. Final Dataset
- **35 numerical features** (all encoded + engineered)
- **70/30 train-test split** with stratification
- **StandardScaler** fitted on training data only

---

## Model Performance

### Deployed model (bundle `20261130.122746`, `dvc repro`)

Source of truth: `models/model_metadata.json`. The decision threshold is chosen on **out-of-fold training predictions** (cost FN:FP = 5:1). The test set is scored only once.

| Metric | Value |
|---|---|
| Test ROC-AUC | **0.848** |
| Test PR-AUC | 0.662 |
| CV ROC-AUC (train, repeated 5×3) | 0.849 ± 0.008 |
| Train–test ROC-AUC gap | 0.017 |
| Brier score | 0.134 |
| Decision threshold (OOF) | **0.18** |
| Recall @ threshold | **88.8%** |
| Precision @ threshold | 46.4% |
| Accuracy @ threshold | 69.8% |

**Why these numbers changed:** the previous version picked its threshold (0.17) on the test set. That made the reported recall and precision optimistic. On top of that, the API encoded `TotalServices` and `TenureGroup` differently from training, so served predictions did not match the evaluated model. Both problems are fixed. Ranking quality is unchanged (ROC-AUC 0.848). The operating-point metrics are now honest out-of-sample estimates.

The comparison tables below come from the original notebook run (threshold 0.5). They are kept as a model-selection reference.

### Models Evaluated

All metrics below (except where noted) use the default 0.5 decision threshold, so models can be compared on equal footing.

| Rank | Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|---|---|
| 🥇 | **Ensemble (LR + GB + CatBoost)** | **0.8470** | 0.6595 | 80.22% | 66.74% | 50.80% | 0.577 | 0.1347 |
| 🥈 | CatBoost | 0.8452 | 0.6642 | 80.22% | 66.44% | 51.52% | 0.580 | 0.1347 |
| 🥉 | Logistic Regression | 0.8446 | 0.6433 | 80.31% | 66.29% | 52.58% | 0.586 | 0.1364 |
| 4 | Gradient Boosting | 0.8396 | 0.6460 | 79.08% | 63.49% | 49.91% | 0.559 | 0.1380 |
| 5 | XGBoost | 0.8358 | 0.6394 | 79.13% | 63.82% | 49.38% | 0.557 | 0.1390 |
| 6 | LightGBM | 0.8324 | 0.6341 | 79.46% | 65.01% | 49.02% | 0.559 | 0.1403 |
| 7 | Random Forest | 0.8278 | 0.6288 | 79.18% | 63.66% | 50.27% | 0.562 | 0.1419 |

With ~26.5% churn, a trivial "nobody churns" classifier would already score ~73.5% accuracy — so **PR-AUC (average precision)** is tracked as the primary metric for the minority (churn) class, and **Brier score** tracks probability calibration (lower = better; these probabilities feed the API and the LLM advisor).

### Selected Model: Soft Voting Ensemble
- **Strategy**: Average predicted probabilities from 3 best models
- **Components**: Logistic Regression + Gradient Boosting + CatBoost
- **Cross-validation**: train-only repeated stratified CV (5 × 3), mean ± SD of ROC-AUC / PR-AUC / Brier in `model_metadata.json` → `cv_ensemble` (older runs: 5-fold ROC-AUC = 0.8479 ± 0.012)
- **Stability**: small train-test gap (ROC-AUC 0.886 → 0.847, Δ0.039; PR-AUC 0.750 → 0.659, Δ0.091) — mild overfitting, well within the range expected for a soft-voting ensemble of tree models

### Model Selection & Hyperparameter Tuning (train only)
Nothing is chosen on the test set. `compare_models_cv()` in `src/train.py` scores all 6 models and the ensemble on the **same** `RepeatedStratifiedKFold` folds of the training split (5 folds × 3 repeats) and reports ROC-AUC, PR-AUC and Brier as **mean ± SD** (`model_metadata.json` → `model_selection`, `cv_ensemble`). The ensemble is compared with the best single model by the paired per-fold PR-AUC difference (`ensemble_vs_best_single`). The per-model test table above is for reference only.

`python -m src.tune` runs an Optuna search per ensemble component on stratified 5-fold CV PR-AUC, starting from the defaults in `MODEL_CONFIGS` (so Logistic Regression uses the same `liblinear` solver and `l1_ratio` parametrisation in tuning and training). The best trial is optimistic (best of 30 on the folds used to pick it), so `select_tuned_params()` re-scores the defaults and the tuned values on **fresh** repeated 5×3 folds (a different seed) and marks the tuned values `adopt: true` only if the mean paired PR-AUC gain is **more than 1 SE** (`src/model_selection.py`). `src/train.py` loads `models/tuned_hyperparameters.json` and uses a model's tuned values only when `adopt` is true and the recorded `baseline_params` still equal the current defaults; the decision and its rationale are stored in `model_metadata.json` → `hyperparameters`. Tuned values are no longer copied into the code by hand.

### Test-Set Evaluation: CIs, Naive Baselines and Lift
The test split is scored once, at the OOF-chosen threshold (`model_metadata.json` → `test_evaluation`):

- **95% bootstrap CIs** (1,000 resamples) for ROC-AUC, PR-AUC, Brier and expected cost per customer.
- **Naive policies** on the same customers: contact everyone, contact no one, and the business rule *month-to-month contract and tenure < 12 months*. Each one reports its cost per customer and the model's saving versus it, with a paired bootstrap CI (`cost_saving_vs_baseline`; a CI above 0 means the model is cheaper).
- **Gains / lift table** for contacting the top 10%, 20% and 30% of scores: precision, share of all churners captured, and lift over the base churn rate.

### Why This Model?
- All 6 models performed within 0.6% ROC-AUC of each other → data is highly linearly separable
- Ensemble adds a small but consistent improvement via model diversity
- Simple averaging is robust and fast for production inference

### Decision Threshold: Cost-Based Tuning
At the default 0.5 cutoff, the ensemble only catches about half of the churners (recall), and every missed churner is a false negative. Acquiring a replacement customer costs an estimated 5-25x more than retaining one (see [Business Problem](#business-problem)), so `find_optimal_threshold()` in `src/evaluate.py` searches for the cutoff that minimizes `COST_FALSE_NEGATIVE × FN + COST_FALSE_POSITIVE × FP` (defaults: 5.0 / 1.0, the conservative low end of that range).

The threshold is **chosen on out-of-fold predictions from the training set, never on the test set**:

1. `oof_ensemble_proba()` in `src/train.py` runs `cross_val_predict` (5-fold stratified) for each ensemble component and averages the probabilities.
2. `select_decision_threshold()` picks the cost-minimizing cutoff on those OOF probabilities.
3. `evaluate_at_threshold()` scores the test set **once** at that fixed cutoff, with 95% bootstrap CIs for cost per customer, precision, recall, ROC-AUC, PR-AUC and Brier.

The chosen cutoff is saved as `decision_threshold` in `models/model_metadata.json`, and the OOF and test numbers are saved under `threshold_analysis`. The API reads the cutoff from there, so it always matches the artifacts it was tuned for. `CHURN_THRESHOLD` is only an optional override, and the service logs a warning when it differs from the trained value. Re-run `python -m src.train` to recompute it, and tune `COST_FALSE_NEGATIVE`/`COST_FALSE_POSITIVE` to match actual retention-offer economics.

### Risk Bands vs. Retention Flag
`/predict` returns two separate signals:

| Field | Meaning | Source |
|---|---|---|
| `retention_flag` | **The decision**: `churn_probability >= decision_threshold` (cost-optimal cutoff above). Use this to decide whether to act. | `decision_threshold` |
| `risk_level` | **A relative band**: where the score ranks among the out-of-fold ensemble scores of the training set. Low = bottom 50%, Medium = 50th–75th percentile, High = 75th–90th, Very High = top 10%. | `model_metadata.json` → `risk_bands` |

`src/risk_bands.py` computes the band cutoffs in `src/train.py` from the same OOF predictions used for the threshold (never the test set), and also stores the OOF score deciles and each band's share and observed OOF churn rate (`risk_bands.oof_band_summary`), as a check that the bands are ordered by actual churn. The old bands were multiples of the threshold (0.5×, 1×, 1.5×), so with a low cost-optimal cutoff most customers landed in "High"/"Very High". The bands and the flag can disagree: with a 5:1 cost ratio the cutoff can sit below the median score, so a "Low"-band customer can still be flagged. Metadata written before `risk_bands` existed falls back to the old rule with a warning until you retrain.

### Probability Calibration
Calibration is checked on what is actually served, the **averaged** ensemble probability, using the out-of-fold training predictions (`src/calibration.py`): a 10-bin reliability table, expected calibration error (ECE), max calibration error and Brier score (`model_metadata.json` → `calibration.oof_uncalibrated`; the test-set reliability table is in `test_evaluation.reliability`).

- If the OOF ECE is at most 0.02, the probabilities are served as they are (`calibration.applied: false`). The current ensemble has OOF ECE ≈ 0.012, so no calibrator is used.
- Otherwise a single Platt calibrator is cross-fitted on the OOF scores and kept only if it lowers the OOF Brier score. It is then applied **after averaging**, both in training (before the threshold and risk bands are chosen) and in `app/churn_service.py`. Platt scaling is monotone, so rankings, ROC-AUC, PR-AUC and gains do not change. SHAP values still explain the averaged, uncalibrated score.

The earlier per-component isotonic calibration (a diagnostic whose models were never deployed) has been removed.

### SHAP Explanations of the Served Ensemble
The risk factors returned by `/predict` explain the probability the API actually serves: the weighted soft-voting average of Logistic Regression, Gradient Boosting and CatBoost. `app/explainer.py` computes per-component SHAP values in **probability** space and combines them with the ensemble weights from `model_metadata.json`:

- Gradient Boosting and CatBoost: `shap.TreeExplainer(model_output="probability", feature_perturbation="interventional")` against a background set (exact).
- Logistic Regression: interventional SHAP of `sigmoid(log-odds)`, estimated with vectorised, fixed-seed antithetic permutation sampling (exactly additive, deterministic, error of a few tenths of a percentage point). `LinearExplainer` alone would only explain the log-odds.

For every prediction, `base_value + sum(SHAP values) = served churn probability`, where `base_value` is the ensemble's mean probability over the background set, so each factor is reported in **percentage points of churn probability**. The background is 100 unscaled training rows, sampled with `RANDOM_STATE` and stored in `models/model_bundle.joblib`; each component pipeline's own preprocessing (the Logistic Regression scaler) is applied to the background and the request before its final estimator is explained. The explainer is built once at API startup and takes a few tens of milliseconds per request. If shap cannot be loaded, `/predict` falls back to the manual EDA rules (`risk_source: "manual"`).

SHAP values are **attributions of the model's score, not causal effects**: "Customer tenure: 3 months, +18 pp" means the model associates that value with a higher score for this customer relative to the background average, not that this customer's churn would drop by 18 points if something changed.

### Model What-If (Not Causal)
`/predict` also returns `model_what_if`: the customer re-scored by the same ensemble with only `Contract` changed (`app/churn_service.py` → `model_what_if`), e.g. for the high-risk test customer (`tests/conftest.py`, current artifacts) `Month-to-month -> Two year: 64.8% -> 35.7% (-29.1 pp)`. Every other field (tenure, charges, ...) is held fixed, and the model learned from observational data in which customers who chose long contracts differ in many unrecorded ways, so this is a property of the model, **not the expected effect of offering a contract**. The LLM receives it under the heading "Model what-if (not causal)" and is instructed to quote it only with that label. Measuring what a retention offer actually does requires an A/B test, or an uplift model (e.g. a two-model/T-learner or `causalml`) trained on data where the offer was randomised.

### Bias-Variance: Train-Test Gap & Regularization
`compute_overfitting_gap()` in `src/evaluate.py` compares train vs. test ROC-AUC/PR-AUC for every model and the ensemble, logging the gap to `model_metadata.json` → `per_model_train_test_gap` / `ensemble` (`roc_auc_gap`, `pr_auc_gap`) on every training run:

| Model | Train ROC-AUC | Test ROC-AUC | Gap | Train PR-AUC | Test PR-AUC | Gap |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8501 | 0.8446 | 0.0056 | 0.6704 | 0.6433 | 0.0271 |
| CatBoost | 0.8876 | 0.8452 | 0.0424 | 0.7503 | 0.6642 | 0.0861 |
| Gradient Boosting | 0.9048 | 0.8396 | 0.0652 | 0.7875 | 0.6460 | 0.1415 |
| XGBoost | 0.9226 | 0.8358 | 0.0868 | 0.8095 | 0.6394 | 0.1701 |
| LightGBM | 0.9283 | 0.8324 | 0.0959 | 0.8219 | 0.6341 | 0.1878 |
| Random Forest | 0.9995 | 0.8278 | 0.1717 | 0.9987 | 0.6288 | 0.3700 |
| **Ensemble (deployed)** | 0.8863 | 0.8470 | **0.0393** | 0.7500 | 0.6595 | **0.0905** |

Logistic Regression generalizes best (smallest gap, by far), while Random Forest overfits the most (near-perfect train scores, worst test scores) — consistent with its lack of early stopping or strong regularization. The ensemble's gap sits between its components, dragged up mainly by the tree models.

The deployed Logistic Regression uses **L2 (ridge) regularization** (`solver="liblinear", C=1.0, l1_ratio=0.0`, see `MODEL_CONFIGS` in `src/train.py`; `penalty` is deprecated since scikit-learn 1.8) — this hyperparameter pair is logged to `model_metadata.json` → `regularization` on every run. As a separate diagnostic, `l1_feature_selection_report()` fits an **L1 (lasso)** Logistic Regression (`C=1.0`) over the same 35 features for embedded feature selection (`model_metadata.json` → `l1_feature_selection`); it zeroes out 3 of 35 features as redundant: `Partner`, `MonthlyCharges`, `TotalServices` (the latter two are likely correlated with other charge/service-count features — see [Feature Engineering](#data-pipeline)). This does not change the deployed model — it's informational only.

---

## GenAI Integration – ChurnGuard AI

### What It Is
An **AI-powered retention chatbot** built with Streamlit + OpenAI GPT-4o-mini that helps customer support agents predict churn risk and get actionable retention strategies in real time.

### Architecture
```
User fills customer form (sidebar)
        ↓
churn_service.py → encodes features → scales → 3 models predict → average probability
        ↓
Returns: churn_probability, risk_level (OOF band), retention_flag, risk_factors,
         model_what_if (not causal), customer_summary
        ↓
llm_client.py → sends prediction context to GPT-4o-mini (retention specialist persona)
        ↓
GPT generates: risk explanation + 2-3 retention actions + agent script
               (factors framed as associations; no invented effect sizes)
        ↓
app.py renders everything in Streamlit chat UI (supports follow-up questions)
```

### Features
- **Real-time churn scoring**: Fill customer profile → instant prediction
- **Risk factor detection**: Highlights specific churn drivers (contract type, payment method, tenure, etc.)
- **AI retention advice**: GPT generates personalised strategies. The prompt forbids invented effect sizes ("reduces churn by X%"): risk factors are presented as associations, and the only numbers it may quote are the labelled model what-if re-scores
- **Agent scripts**: Ready-to-use phrases for customer conversations
- **Multi-turn chat**: Follow-up questions like "What if we offer a 1-year contract?"
- **General chat mode**: Ask about churn KPIs and retention best practices without a customer loaded

### Components

| File | Role |
|---|---|
| `app/churn_service.py` | Loads trained models, encodes customer input (35 features), runs soft-voting prediction, detects risk factors |
| `app/llm_client.py` | OpenAI integration (sync + async clients) with "ChurnGuard AI" retention persona, supports multi-turn history |
| `app/app.py` | Streamlit UI – sidebar form, prediction display, chat interface |

---

## REST API

### What It Is
A **FastAPI REST service** that exposes the churn prediction model over HTTP, allowing any application (CRM systems, mobile apps, automated scripts) to get predictions programmatically — without the Streamlit UI.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — returns `{"status": "ok", "version": "1.0.0", "model_version": "..."}` (`"degraded"` with `model_version: null` if the model bundle cannot be loaded) |
| `GET` | `/model/metadata` | Training metrics, model components, and training date |
| `POST` | `/predict` | Accepts a customer profile, returns churn probability + risk band + retention flag + SHAP factors + model what-if (not causal) |
| `POST` | `/advice` | Runs prediction + calls GPT for personalised retention strategies |

### Architecture
```
Client (any app) → POST /predict → schemas.py validates input
     → churn_service.py encodes + 3-pipeline ensemble (model_bundle.joblib) → PredictionResponse (incl. model_version)

Client → POST /advice → prediction step above
     → llm_client.py sends context to GPT → AdviceResponse (prediction + advice)
```

### Key Design Decisions
- **Model preloading**: The model bundle loads at startup (lifespan handler), so the first request isn't slow; its feature names are checked against the serving schema and library version drift is logged as a warning
- **No logic duplication**: Routers call the same `predict_churn()` and `get_retention_advice()` used by Streamlit
- **Async /advice**: The advice endpoint uses `AsyncOpenAI` for non-blocking LLM calls under load
- **API key auth**: Optional `X-API-Key` header middleware — activated when `API_KEY` is set in environment
- **Strict validation**: `Literal` types reject invalid inputs before they reach the model (e.g., `"Contract": "Weekly"` → 422), and a `model_validator` rejects profiles the training data never contains: `MultipleLines` must be `"No phone service"` exactly when `PhoneService` is `"No"`, the six internet add-ons must be `"No internet service"` exactly when `InternetService` is `"No"`, and `TotalCharges` must lie within 0.5x–2x `MonthlyCharges × tenure` (at most 2x `MonthlyCharges` when tenure is 0)
- **Structured errors**: 422 for validation, 500 for model failures, 502 for LLM failures; 5xx bodies are generic and the details only go to the log
- **CORS with production warning**: `API_CORS_ORIGINS=["*"]` by default; logs a warning if left open in production
- **Interactive docs**: Auto-generated Swagger UI at `/docs`

### Running the API
```bash
uvicorn api.main:app --reload          # Development (auto-reload)
uvicorn api.main:app --workers 4       # Production (multiple workers)
```

---

## Testing

### Test Suite
The project includes **172 tests** covering the core logic, configuration, logging, training pipeline, and API endpoints.

| Test File | Tests | Coverage |
|---|---|---|
| `test_api.py` | 40 | All 4 API endpoints, input validation (422s), error handling, edge cases |
| `test_churn_service.py` | ~40 | Feature encoding, prediction pipeline, SHAP, fallback rules, summaries |
| `test_explainer.py` | ~13 | Ensemble SHAP additivity (base + sum = served probability), LR SHAP vs brute-force Shapley, latency |
| `test_config.py` | ~18 | Default values, types, path validation, env overrides |
| `test_evaluate.py` | ~12 | Metrics computation, confusion matrix, ROC, model comparison |
| `test_log_config.py` | ~10 | Handler setup, file creation, log writing, suppression |
| `test_train.py` | ~10 | Data loading, splitting, scaling, stratification, leakage detection |

### Running Tests
```bash
# Run all tests
python -m pytest tests/ -v

# Run only API tests
python -m pytest tests/test_api.py -v

# Run with short traceback
python -m pytest tests/ -v --tb=short
```

---

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request to `master`:

| Job | What it checks |
|---|---|
| `lint` | `ruff check .` (config in `pyproject.toml`, notebooks excluded) |
| `unit-tests` | Full stack from `requirements.txt` on Linux, `pytest -m "not smoke"` (SHAP tests run here; they skip on hosts where SHAP's native DLL is blocked) |
| `training-smoke` | `pytest -m smoke`: trains the real pipeline on a 300-row stratified sample, checks the bundle round-trips, the test PR-AUC clears 0.40 and the MLflow run is logged; then `dvc dag` |
| `api-only` | Only `requirements-api.txt` (what the image installs) + pytest/httpx: API, churn service, bundle, explainer and train/serve parity tests |
| `docker-smoke` | `docker build`, run the container, wait for `GET /health` = `ok`, `POST /predict` returns a probability and `model_version` |

Run the same checks locally:
```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -m "not smoke"     # unit tests
python -m pytest -m smoke           # ~1-2 min end-to-end training smoke test
```

---

## Data & Model Versioning, Experiment Tracking

### `params.yaml`
All training knobs live in `params.yaml`: `seed`, `split.test_size`, `cost.false_negative` / `cost.false_positive`, `cv.folds` / `cv.n_repeats`, `tune.n_trials` and the default hyperparameters of every model (`models`). `src/train.py` and `src/tune.py` read it via `src/params.py`; missing keys fall back to `config.py`. Tuned values (`models/tuned_hyperparameters.json`) still replace a default only when tuning adopted them against those same defaults.

### DVC pipeline (`dvc.yaml`)
```bash
dvc repro            # prepare -> train, re-running only what changed
dvc status           # which stage is stale (deps, params or outputs changed)
dvc params diff      # params.yaml changes vs. HEAD
dvc metrics show     # numbers from models/model_metadata.json
```
`prepare` builds `data/processed/telco_churn_cleaned.csv` from the raw CSV; `train` depends on it, the training code, `params.yaml` and `models/tuned_hyperparameters.json`, and writes `models/model_bundle.joblib` with `models/model_metadata.json` as its metrics file. Hashes are recorded in `dvc.lock` (commit it with the artifacts).

The outputs are small (~1 MB CSV, ~80 KB bundle) and declared `cache: false`, so they stay in git: the Docker build and CI work from a plain checkout, no `dvc pull` needed.

**Remote.** The default DVC remote is the local directory `../dvc-remote-telco` (next to the repo; `.dvc/config` stores it relative to `.dvc/`). It is used once an output moves to the DVC cache: drop `cache: false`, `git rm --cached <file>`, `dvc commit`, `dvc push`. To use shared storage instead, without committing credentials:
```bash
dvc remote add -d shared s3://my-bucket/telco-churn     # or gdrive://, azure://, ssh://
dvc remote modify --local shared access_key_id ...      # goes to .dvc/config.local (gitignored)
```

### MLflow
Every `python -m src.train` run is an MLflow run: the flattened `params.yaml`, the final component hyperparameters, test/train/CV metrics, the decision threshold and OOF cost, tags (`model_version`, git SHA, data SHA-256) and the bundle + metadata as artifacts. `python -m src.tune` logs one run per tuned model with a nested run per Optuna trial.

Runs are stored locally in `mlruns/` (gitignored): `mlruns/mlflow.db` (SQLite; MLflow 3 refuses the bare `./mlruns` file backend by default) and `mlruns/artifacts/`.
```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```
Set `MLFLOW_TRACKING_URI` to log to a tracking server instead, `MLFLOW_DISABLED=1` (or `--no-mlflow`) to skip tracking. Without mlflow installed (the API image) training still runs, untracked.

---

## Installation & Setup

### Prerequisites
- Python 3.11+
- OpenAI API key

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/pitelet222/telco-churn-prediction.git
cd telco-churn-prediction

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Install dependencies + editable package
pip install -r requirements.txt
pip install -e .              # required — makes config, app, api, src importable

# 4. Set up your OpenAI API key
copy .env.example .env
# Edit .env and add your key: OPENAI_API_KEY=sk-your-key-here

# 5. Run the chatbot
streamlit run app/app.py
```

The app will open at `http://localhost:8501`.

---

## Usage

### Streamlit Chatbot
1. **Fill in customer details** in the sidebar (gender, tenure, contract, services, charges, etc.)
2. Click **"🔍 Predict Churn Risk"**
3. View the **churn probability**, **risk band** (Low/Medium/High/Very High, relative to training scores), the **retention action flag** (score ≥ decision threshold), the **risk factors** and the **model what-if (not causal)** contract re-scores
4. Read the **AI-generated retention strategy** with specific actions and an agent script
5. Ask **follow-up questions** in the chat (e.g., "What discount should we offer?")

### REST API
1. Start the server: `uvicorn api.main:app --reload`
2. Open **Swagger docs**: `http://127.0.0.1:8000/docs`
3. Use **POST /predict** with a customer JSON payload to get a churn prediction
4. Use **POST /advice** to also get AI-generated retention recommendations

**Example (Python):**
```python
import requests

customer = {
    "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes",
    "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaymentMethod": "Electronic check",
    "PaperlessBilling": "Yes", "MonthlyCharges": 85.50,
    "TotalCharges": 256.50,
}

response = requests.post("http://127.0.0.1:8000/predict", json=customer)
print(response.json())
# → {"churn_probability": 0.7576, "risk_level": "Very High", "retention_flag": true,
#    "decision_threshold": 0.18, "model_what_if": [...], ...}
```

---

## Configuration

All settings live in `config.py` (Pydantic `BaseSettings`). They can be overridden via environment variables or a `.env` file — environment variables always take priority.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | `""` | Required for chatbot & /advice endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `ENVIRONMENT` | `development` | `development` \| `staging` \| `production` |
| `CHURN_THRESHOLD` | unset | Optional override of the trained `decision_threshold` in `model_metadata.json` (a warning is logged on mismatch) |
| `COST_FALSE_NEGATIVE` | `5.0` | Relative cost of a missed churner — used by `find_optimal_threshold()` |
| `COST_FALSE_POSITIVE` | `1.0` | Relative cost of an unneeded retention offer — used by `find_optimal_threshold()` |
| `API_KEY` | `""` | If set, all API requests require `X-API-Key` header |
| `API_CORS_ORIGINS` | `["*"]` | Restrict in production |
| `SHAP_TOP_N` | `5` | Number of SHAP factors shown |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

See `.env.example` for the full list with defaults.

---

## Docker

The API can be deployed as a Docker container using the included multi-stage `Dockerfile` and `docker-compose.yml`.

```bash
# Build and start the API
docker compose up --build -d

# Check it's running
curl http://localhost:8000/health
# → {"status": "ok", "version": "1.0.0", "model_version": "20261130.114133-70dba9f8"}

# Stop
docker compose down
```

The image uses `requirements-api.txt` (lighter than the full `requirements.txt`) and runs Uvicorn on port 8000. Environment variables are loaded from `.env` via `env_file` in `docker-compose.yml`.

---

## Technologies Used

| Category | Tools |
|---|---|
| **Data Analysis** | Pandas, NumPy, SciPy, Statsmodels |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Machine Learning** | Scikit-Learn, XGBoost, LightGBM, CatBoost, SHAP |
| **Generative AI** | OpenAI GPT-4o-mini |
| **Web App** | Streamlit |
| **REST API** | FastAPI, Uvicorn, Pydantic |
| **Testing** | Pytest (172 tests) |
| **CI/CD** | GitHub Actions |
| **Configuration** | Pydantic Settings, python-dotenv |
| **Serialisation** | Joblib (model persistence) |

---

## Author

Developed as a final project for the Ironhack Data Science Bootcamp (2026).
