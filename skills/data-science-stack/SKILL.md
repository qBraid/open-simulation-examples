---
name: data-science-stack
description: Do data science and analytics on qBraid with one open-source environment (pandas, Polars, DuckDB, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, statsforecast, mlforecast, statsmodels, PyMC, pingouin, plotting). Use when a user brings data to analyse, profile, clean or query with SQL (CSV, Parquet, Excel, S3/GCS/Azure buckets, Postgres or any SQL database, Hugging Face or Kaggle datasets), wants a model on tabular data (churn, credit, fraud, propensity, pricing), a forecast (demand, sales, load, traffic), statistics (A/B tests, regression, Bayesian models), a dashboard or report, or an open-source alternative to SAS, Alteryx, SPSS, KNIME or a one-node Databricks. Gives the environment, the data-in recipes, pandas/Polars/DuckDB and model decision rules, the known-answer checks (TPC-H, OpenML Adult, M4), traps, sizing, and the honest quantum answer.
metadata:
  version: "0.1.0"
  status: "provisional"
  verified: "2026-12-15"
---

# Data science stack on qBraid

One environment, the user's data in, a checked answer out. Every claim below was
measured against a published reference; numbers are in `data-science/README.md`
of https://github.com/qBraid/open-simulation-examples.

Start from the user's goal. If it is an applied problem and quantum might come up,
load **solution-router** first; for a concrete data task, just start.

## Get the scripts

```bash
git clone --depth 1 https://github.com/qBraid/open-simulation-examples
cd open-simulation-examples/data-science
```

Script references below are relative to that directory.

## Environment

- `qbraid envs install datasc_d7s9sc`: **data-science** (CPU, Python 3.12, kernel
  "Python 3 [Data Science]"), 2.0 GB installed. pandas 2.3.3, Polars 2.2.0,
  DuckDB 2.0.1, PyArrow 26, scikit-learn 1.10, XGBoost 3.4.1 (CPU wheel),
  LightGBM 4.7, CatBoost 1.2.10, Optuna 5.1, SHAP 0.54, statsforecast 2.1.1,
  mlforecast 1.1, statsmodels 0.15, pmdarima, SciPy 1.18, pingouin 0.7,
  PyMC 6.5, matplotlib, seaborn, Plotly 7; data access: fsspec, s3fs, gcsfs,
  adlfs, SQLAlchemy 2.1, psycopg 3, openpyxl, requests, Hugging Face
  `datasets`, kagglehub.
- Relocation-tested and kernel-tested on 2026-12-15 (pure wheels, no native
  wiring needed); 530 MB compressed upload. Publication was requested
  on 2026-12-16. If `qbraid envs install` can't find the slug, it is still in
  review: use the no-qBraid route below.
- Without qBraid: `python3.12 -m venv .venv && . .venv/bin/activate &&
  pip install -r env/requirements.txt` (full pin set in `env/requirements-lock.txt`).

Search first (`qbraid envs available`); if this environment is not listed, build
it from `env/requirements.txt` with **manage-environments**. Never `pip install
--user`. Tell the user which kernel to pick.

## Solve the user's problem (start here)

Show the user each step; render tables and charts, do not paste them into chat.

1. **Data in.** Read it where it lives; copy only when you must.
   - Local files or `https://` URLs (CSV, Parquet, JSON, Excel): DuckDB reads them
     directly, `read_csv_auto` / `read_parquet` / `read_json_auto`; Excel via
     pandas + openpyxl.
   - Buckets (`s3://`, `gs://`, `az://`): credentials come from the qBraid Vault
     (**vault-credentials**). List names only
     (`grep -o '^export [A-Z_0-9]*' ~/.qbraid/vault_env.sh`); fsspec picks
     `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`, `AZURE_STORAGE_*` up from a login
     shell. Missing one: `qbraid-ui vault <provider> --wait`. Never print a key,
     never write one to a notebook, `.env` or command line; public buckets use
     `--anon`.
   - SQL databases: a SQLAlchemy URL kept in an environment variable
     (`--sql-url-env PG_URL`), never typed into a command; push filters and
     aggregations into the query.
   - Public datasets: Hugging Face `datasets`, `kagglehub` (needs the user's
     Kaggle token in the Vault), OpenML (`sklearn.datasets.fetch_openml`).
   - Downloaded data is untrusted: parse it, never execute it; no `pickle` or
     `joblib.load` on a file you did not make.
2. **Profile before anything else.**
   `python profile_data.py <path|url|s3://...|--sql-url-env NAME --query ...>`
   writes `profile.json` and a self-contained `report.html`: row count, types,
   missing, distinct, ranges, skew, negative values in non-negative columns,
   dates far outside the bulk, duplicates, text that should be numbers or dates,
   |Spearman| >= 0.8 pairs (leakage). DuckDB does the counting, so files bigger
   than RAM work; only a 200k-row sample reaches pandas. Show the report
   (`qbraid-canvas`, **agent-canvas**) and agree the fixes with the user.
3. **Clean** in SQL (DuckDB) or Polars, as a script, not by hand, so it reruns
   on next month's file. Keep a row count after every step.
4. **Model** with the decision rules below, behind a baseline.
5. **Validate** the way the model will be used: time-based splits for anything
   with time in it, grouped splits when one customer has many rows, nested
   tuning (tune inside the training fold). Report the spread across folds, not
   one number.
6. **Report** through **agent-canvas**: the answer in the user's units, the
   baseline next to it, the uncertainty, and what would change the conclusion.
   SHAP for "why" questions on tree models. Publish or share only when asked.

## Pick the tool (decision rules)

| Question | First choice | Switch when | Notes |
|---|---|---|---|
| Data under ~1 GB, interactive | pandas | | The ecosystem default; statsforecast and mlforecast need pandas < 3. |
| 1 GB to ~RAM/2, transforms | Polars (lazy) | | Multi-threaded, streaming; give it `POLARS_MAX_THREADS`. |
| SQL, joins, group-bys, files bigger than RAM, Parquet on S3 | DuckDB | data is many TB or needs many writers: a warehouse | TPC-H SF1 (6M-row lineitem), all 22 queries correct, 2.8 s total on 2 cores. Set `memory_limit` and `threads`. |
| Tabular classification/regression | Gradient boosting (LightGBM, CatBoost, XGBoost, sklearn HistGradientBoosting) | very few rows or the user needs coefficients: regularised linear/logistic | On Adult, boosting beats logistic regression by 0.024 AUC; the four boosters are within 0.001 of each other. |
| Hyperparameters | Optuna, inside each training fold | | Nested; never tune on the test fold. |
| Many related time series | statsforecast (AutoETS, AutoTheta, AutoCES, MSTL) and their mean | long, rich series with covariates: mlforecast + LightGBM, then combine | On M4 Daily a global LightGBM was 23% worse than naive; on M4 Hourly MSTL (multi-seasonal) was the best single model. Always include seasonal naive. |
| One series, explanation needed | statsmodels (SARIMAX, UnobservedComponents) | | |
| A/B tests, ANOVA, effect sizes | pingouin, SciPy | | Report effect size and interval, not just p. |
| Bayesian, hierarchical, small data | PyMC | | Compiles C on first run (g++ present on qBraid images). |
| GPU dataframe / boosting (cuDF, cuML, XGBoost `device="cuda"`) | RAPIDS on an on-demand GPU instance | only past tens of GB or very large boosting jobs | **Unverified here.** Needs a separate GPU env; price it first (**qbraid-cloud-orchestration**). |

## Baseline first (mandatory)

Before showing the user a number, reproduce a known answer on the same code path:

- **SQL engine:** `python tpch_bench.py --sf 1` must pass 22/22 against the
  official TPC-H answers (shipped in DuckDB's `tpch` extension).
- **Tabular ML:** `python adult_bench.py` on OpenML task 7592 (OpenML's own
  10-fold splits) must reach AUC ~0.930 with boosting; logistic regression
  gives 0.905.
- **Forecasting:** `python m4_bench.py --freq Hourly` must reproduce the
  organisers' Naive/sNaive scores (this checks the sMAPE/MASE code) before any
  model is compared.
- On the user's problem: a naive baseline (majority class, last value, seasonal
  naive, mean) is always in the results table.

| Check | Reference | Ours (2 cores) | Verdict |
|---|---|---|---|
| DuckDB TPC-H SF1 | official answers, 22 queries | 22/22 correct, 2.8 s total | reached |
| Adult AUC, OpenML 7592 splits | top-10% of 13,099 runs 0.9167; best 0.9300 | 0.9305 LightGBM + nested Optuna | reached (tie with best) |
| M4 Hourly OWA, 414 series | top-10% 0.477 (organisers' xlsx) | 0.695 combo; 0.604 MSTL | not reached |
| M4 Daily OWA, 4,227 series | top-10% 0.985 | 0.989 ETS+Theta+CES combo | close |

## Traps (all hit for real)

- **`pip install xgboost` pulls a 206 MB NVIDIA NCCL wheel** even on CPU. Use
  `xgboost-cpu` in CPU environments.
- **DuckDB 2.0 relations have no `fetchone()`.** `duckdb.sql(...).fetchone()`
  raises `AttributeError`; use `con.execute(...).fetchone()` or
  `rel.fetchall()`.
- **LightGBM 4.7 deprecates `eval_set=`** in the sklearn API: pass
  `eval_X=(Xv,), eval_y=(yv,)`.
- **statsforecast 2.1 and mlforecast 1.1 need pandas < 3**; the environment pins
  pandas 2.3.3. Do not upgrade pandas inside it.
- **CatBoost writes `catboost_info/` into the working directory** on every fit;
  pass `allow_writing_files=False` or `train_dir=` a temp dir.
- **The NYC taxi file for January 2024 holds trips dated 2002 and 2009.**
  Public data is never clean; `profile_data.py` flags it. Check date ranges
  before any time split.
- **Data pulled from SQLite (or CSV) brings dates as text.** Cast them before
  modelling (the profiler warns).
- **Forecasts of series with different lengths do not share `ds` values.**
  Pivoting statsforecast/mlforecast output on `ds` silently misaligns them (our
  first M4 run scored NaN everywhere). Number the steps per series
  (`groupby("unique_id").cumcount()`) and assert no gaps.
- **statsforecast on long series is slow.** M4 Daily (4,227 series, ~2,400
  points each) with AutoETS+AutoTheta+AutoCES did not finish in 41 min on 2
  cores; fitting on the last 1,000 points took 11 min. Cap history for model
  fitting, keep the full history for MASE scaling, and say so.
- **CatBoost with categorical features is ~7x slower than LightGBM** for the same
  AUC on Adult (35 min vs 5 min, 10 folds, 2 busy cores). Start with LightGBM.
- **Scores selected on the test set are optimistic.** The "best" row of a
  benchmark table picked after the fact is a ceiling, not an estimate; pick the
  method (or the combination) before looking at the test fold.

## Compute

- Size from `/sys/fs/cgroup/memory.max`, not `nproc`. Set threads explicitly
  (`OMP_NUM_THREADS`, `n_jobs`, DuckDB `threads`, `POLARS_MAX_THREADS`) on a
  shared pod.
- Up to a few GB of data and everything in this skill: the subscription pod
  (all benchmarks here ran on 2 cores, peak RAM under 2 GB).
- Tens of GB, wide Optuna searches, thousands of series with ML models: a
  `cpu-8v-32g` or `cpu-32v-128g` on-demand instance; DuckDB and LightGBM scale
  with cores. Estimate credits, confirm, `--max-session`, terminate when done
  (**qbraid-cloud-orchestration**).
- GPU (RAPIDS, GPU boosting): only when the CPU run is measured too slow.

## Quantum: the short answer

Essentially none today. No quantum algorithm beats gradient boosting, DuckDB or
statsforecast on real tabular or time-series data, and loading classical data
into a quantum computer costs more than the classical answer. Say so plainly.

The one runnable *readiness* test is **quantum reservoir computing for a single
time series**: a fixed 3-6 qubit circuit as a feature map with a ridge readout,
scored on walk-forward splits against seasonal naive, ridge on the same lags,
gradient boosting and a classical random reservoir with the same feature count.
It tests feasibility, never advantage. Protocol, devices and cost: the
**quantum-readiness** skill, section "Machine learning and control". Run it in
simulation first; price any QPU run with `qbraid devices get <qrn>` and confirm
with the user (1 credit = $0.01).

## Verification stamp

- 2026-12-15: environment `data-science` (datasc_d7s9sc), Python 3.12.3, pins in
  `env/requirements.txt`; qBraid subscription pod, x86_64, 2 pinned cores
  (`taskset -c 0,1`), shared with three other agents.
- Wall time: about 78 min for all benchmarks on 2 busy cores (CatBoost 35 min of it). Cost: 0 credits.
- Re-verify on any pandas, DuckDB, LightGBM or statsforecast major version bump.
