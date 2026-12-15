# Data science on one node: DuckDB, gradient boosting and statsforecast, checked against published answers

**Problem.** Most analytics work is "here is my data, tell me something true about
it": SQL over files, a model on a table, a forecast, a statistical test, a report.
The commercial answers are SAS, Alteryx, SPSS or a Databricks cluster. This example
asks whether one open-source qBraid environment on a 2-core slice of a qBraid pod
gets the *same answers* as the published references, and how fast. It is also the
starting point an agent uses when a user brings their own data
(`profile_data.py`).

Stack: DuckDB 2.0.1, Polars 2.2, pandas 2.3, scikit-learn 1.10, LightGBM 4.7,
XGBoost 3.4.1 (CPU), CatBoost 1.2.10, Optuna 5.1, statsforecast 2.1.1,
mlforecast 1.1, statsmodels 0.15 and more (`env/requirements.txt`). Agent skill:
[`skills/data-science-stack/`](../skills/data-science-stack/SKILL.md).

## What "top-10%" means here, and where this lands

| Benchmark | Reference (source) | Top-10% bar | Ours, 2 cores | Verdict |
|---|---|---|---|---|
| [TPC-H SF1](#1-sql-engine-tpc-h-sf1-all-22-queries-tpch_benchpy), DuckDB | Official TPC-H answer set (shipped in DuckDB's `tpch` extension) | all 22 queries correct | 22/22 correct, 2.8 s for all 22 (sum of medians) | **Reached** |
| [OpenML 7592 Adult](#2-tabular-ml-openml-task-7592-adult-census-income-adult_benchpy), AUC, 10-fold | 13,099 runs on [openml.org/t/7592](https://www.openml.org/t/7592) | AUC 0.9167 (90th pct); best run 0.9300 | 0.9305 (LightGBM + nested Optuna); 0.9294-0.9304 untuned boosters | **Reached** (level with the best OpenML run) |
| [M4 Hourly](#3-forecasting-m4-competition-hourly-and-daily-m4_benchpy), 414 series | M4 organisers' scores (Makridakis et al., IJF 2020) | OWA 0.477 (10th pct of 49 submissions) | OWA 0.695 pre-declared combo; 0.604 best single (MSTL) | **Not reached** |
| [M4 Daily](#3-forecasting-m4-competition-hourly-and-daily-m4_benchpy), 4,227 series | same | OWA 0.985 | OWA 0.989 (ETS+Theta+CES combo) | **Close** (0.4% off) |
| [Bring your own data](#4-bring-your-own-data-profile_datapy) | Public data with known defects (NYC TLC taxi, NOAA on S3, SQLite) | finds the defects | 2,964,624 rows profiled; out-of-range dates and negative fares flagged in 34 s | Works (no ranking) |

All AUC, sMAPE, MASE and OWA numbers above are on the full official test sets,
not subsets.

## Results

### 1. SQL engine: TPC-H SF1, all 22 queries (`tpch_bench.py`)

DuckDB generates the TPC-H data at scale factor 1 (6,001,215 `lineitem` rows,
24 s), runs each of the 22 queries once to warm up and three times timed, and
compares every row and every column with the **official TPC-H answer set** that
DuckDB's `tpch` extension ships (`tpch_answers()`); numbers must agree to 1e-6
relative or one cent. Two threads, `memory_limit = 3GB`.

**22 of 22 queries match the official answers.** Sum of medians 2.80 s, geometric
mean 0.104 s per query, slowest Q18 (0.39 s); generating the data took 24 s.

| Query | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Q11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| median s | 0.175 | 0.045 | 0.099 | 0.072 | 0.093 | 0.047 | 0.098 | 0.079 | 0.278 | 0.139 | 0.022 |

| Query | Q12 | Q13 | Q14 | Q15 | Q16 | Q17 | Q18 | Q19 | Q20 | Q21 | Q22 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| median s | 0.104 | 0.275 | 0.101 | 0.089 | 0.095 | 0.121 | 0.392 | 0.086 | 0.100 | 0.218 | 0.071 |

Verdict: **reached** (22/22 correct). TPC-H has no published "top-10%" timing for
2 cores of a shared VM; the timings are context, not a ranking. Audited TPC-H
results are on dedicated hardware and are not comparable.

### 2. Tabular ML: OpenML task 7592, Adult census income (`adult_bench.py`)

Binary task (income > $50K), 48,842 rows, 14 features (8 categorical), 23.9%
positive. We use **OpenML's own 10-fold stratified splits** for task 7592, so the
AUC is directly comparable to the 13,099 runs uploaded to that task
(`references/openml_adult_7592.json`, rebuilt by `fetch_references.py` from the
OpenML API on 2026-12-15). The bar is the 90th percentile of those runs (AUC
0.9167); the best run is 0.93001 (run 10288865, a scikit-learn pipeline).
Early stopping uses a 10% slice of each *training* fold; the test fold is never
seen until scoring. AUC is pooled over the 10 test folds (the per-fold mean is
within 0.0001).

| Model | AUC (pooled) | per-fold mean ± sd | Time, 10 folds |
|---|---|---|---|
| Logistic regression (one-hot, scaled) | 0.9053 | 0.9054 ± 0.0057 | 13 s |
| sklearn HistGradientBoosting (native categoricals) | 0.9294 | 0.9295 ± 0.0041 | 158 s |
| LightGBM (fixed params, lr 0.02, early stopping) | 0.9303 | 0.9303 ± 0.0039 | 295 s |
| XGBoost 3.4 (hist, native categoricals) | 0.9302 | 0.9302 ± 0.0041 | 381 s |
| CatBoost 1.2 (ordered target statistics) | **0.9304** | 0.9304 ± 0.0037 | 2,107 s |
| LightGBM + Optuna, nested (10 TPE trials x 3 inner folds per outer fold) | **0.9305** | 0.9306 ± 0.0037 | 472 s |
| *OpenML top-10% bar (90th percentile of 13,099 runs)* | *0.9167* | | |
| *OpenML best run (10288865)* | *0.9300* | | |

Verdict: **reached**. All four boosters clear the bar and are level with the best
of 13,099 OpenML runs (the 0.0003 difference is a tenth of the fold standard
deviation: a tie, not a win). Boosting beats logistic regression by 0.024 AUC;
the choice of booster matters less than 0.001. CatBoost was 7x slower than
LightGBM for the same AUC (times inflated by a shared, loaded pod).

### 3. Forecasting: M4 Competition, Hourly and Daily (`m4_bench.py`)

The official M4 train/test files (github.com/Mcompetitions/M4-methods), **all**
414 hourly series (horizon 48) and **all** 4,227 daily series (horizon 14). sMAPE
and MASE follow the M4 guide, and OWA is computed relative to the organisers'
published Naive2 scores. The reference numbers, including the top-10% bar
(the 10th-percentile OWA over all ranked submissions), come from the organisers'
`Evaluation and Ranks.xlsx` (Makridakis, Spiliotis & Assimakopoulos, *IJF*
36(1), 2020), parsed by `fetch_references.py`.

**Metric check first:** our Naive and seasonal-naive forecasts must reproduce
the organisers' sNaive/Naive2 scores; they do (table below).

The pre-declared entry is the **equal-weight combination of the statistical
models** (the M4 lesson: combinations beat single models). Rows marked "after the
fact" are the best single model, a ceiling, not an estimate.

**Hourly** (414 series, h = 48, MASE seasonality 24; statsforecast 422 s,
mlforecast 15 s on 2 cores):

| Method | sMAPE | MASE | OWA | Note |
|---|---|---|---|---|
| Seasonal naive, ours | **13.912** | **1.193** | 0.628 | equals the organisers' sNaive (13.912 / 1.193): metric code checked |
| AutoTheta, ours | 18.156 | 2.456 | 1.007 | organisers' Theta: 18.138 / 2.455 |
| AutoETS | 17.192 | 1.606 | 0.803 | |
| AutoCES | 19.667 | 1.178 | 0.781 | |
| MSTL (24 h + 168 h seasons, ETS trend) | 13.763 | 1.102 | **0.604** | best single, after the fact |
| LightGBM via mlforecast (lags 1-24, 48...168) | 11.575 | 1.442 | 0.616 | |
| **Combo ETS+Theta+CES+MSTL** (pre-declared) | 15.219 | 1.346 | **0.695** | |
| Combo stats + LightGBM | 13.649 | 1.242 | 0.631 | |
| *M4 top-10% bar (10th percentile of 49 ranked submissions)* | | | *0.477* | |
| *M4 winner, Smyl ES-RNN* | *9.328* | *0.893* | *0.440* | |
| *Best Hourly submission (Doornik, Hendry & Castle)* | *8.913* | *0.801* | *0.410* | |

Verdict: **not reached** (0.695 pre-declared, 0.604 at best after the fact, vs
0.477). Off-the-shelf univariate models and a default global LightGBM sit
between seasonal naive and the field. The winners used hybrid ES-RNN models and
model ensembles tuned to hourly data.

**Daily** (4,227 series, h = 14, MASE seasonality 1; statistical models fit on
the last 1,000 points of each series, see Limits; statsforecast 651 s,
mlforecast 32 s):

| Method | sMAPE | MASE | OWA | Note |
|---|---|---|---|---|
| Naive, ours | **3.045** | **3.278** | 1.000 | equals the organisers' Naive2 (3.045 / 3.278): metric code checked |
| AutoETS | 3.039 | 3.238 | 0.993 | |
| AutoTheta | 3.066 | 3.250 | 0.999 | organisers' Theta: 3.053 / 3.262 |
| AutoCES | 3.127 | 3.292 | 1.016 | |
| LightGBM via mlforecast | 3.716 | 4.045 | 1.227 | worse than naive |
| **Combo ETS+Theta+CES** (pre-declared) | 3.026 | 3.227 | **0.989** | best of ours |
| Combo stats + LightGBM | 3.103 | 3.330 | 1.017 | |
| *Organisers' Comb benchmark (SES+Holt+Damped)* | *2.980* | *3.203* | *0.978* | |
| *M4 top-10% bar* | | | *0.985* | |
| *Best Daily submission (Pawlikowski et al.)* | *2.452* | *2.642* | *0.806* | |

Verdict: **close** (0.989 vs 0.985, 0.4% off; the organisers' own Comb benchmark
also beats it). Daily M4 series are close to random walks: nearly everything
lands within 2% of naive, and a global LightGBM is 23% *worse* than naive. The
next step that would decide it: add the damped-trend ETS of the Comb benchmark to
the combination and fit on the full history (about 2x the time).

### 4. Bring your own data (`profile_data.py`)

`profile_data.py <source>` takes a local path, an `https://` URL, an `s3://`,
`gs://` or `az://` object (credentials from the environment, e.g. the qBraid
Vault exports; `--anon` for public buckets), or a SQL query through any SQLAlchemy
URL kept in an environment variable (`--sql-url-env NAME`, so the password never
appears on a command line). DuckDB does the counting, so files larger than RAM
work; only a 200k-row sample reaches pandas for plots and correlations. Output:
`profile.json` and a self-contained `report.html` with a "check these first" list.

Tested on 2026-12-15:

| Source | Path | Rows x cols | Time | What it flagged |
|---|---|---|---|---|
| NYC TLC yellow taxi, Jan 2024, Parquet over HTTPS | `results/profile_nyc_taxi/` | 2,964,624 x 19 | 34 s | 5 pickups dated 2002-2009 in a January 2024 file; 37,448 negative fares (and matching negative surcharges); `trip_distance` skew 349; 4.7% missing `passenger_count` |
| NOAA GHCN-Daily 1850, public S3 bucket (`--anon`) | (not kept) | 14,604 x 8 | 3 s | empty flag columns (99-100% missing); negative values in `DATA_VALUE` (temperatures, expected) |
| SQLite table via SQLAlchemy | (not kept) | 49,160 x 19 | 2 s | dates stored as text: cast them |

Warnings are prompts for the analyst, not
verdicts: negative taxi fares are refunds and voids, negative temperatures are
real.

## Reproduce

```bash
qbraid envs install datasc_d7s9sc       # or: python3.12 -m venv .venv && pip install -r env/requirements.txt
PY=~/.qbraid/environments/<data-science env>/pyenv/bin/python ./run_all.sh
```

`run_all.sh` pins two cores (`taskset -c 0,1`) and sets thread counts. Datasets are
downloaded at run time into `~/.cache/ose-data-science/` (M4 95 MB, OpenML 8 MB);
TPC-H is generated in a temp file and deleted. `fetch_references.py` rebuilds
`references/*.json` from OpenML and the M4 repository. Nothing downloaded is
executed.

## Limits (honest)

- **Shared, loaded machine.** All timings are from 2 pinned cores of a 4-vCPU pod
  that three other agents were using (load average 7-12), so they are slow and
  noisy; the CatBoost time in particular is inflated. Treat them as upper bounds.
- **TPC-H** at SF1 only (fits in RAM). It checks correctness and gives single-node
  context; it is not an audited TPC result and says nothing about SF100+.
- **Adult** is one well-studied dataset. The OpenML pool contains many weak
  or default-parameter runs, so the 90th percentile is a soft bar; the
  meaningful comparison is the tie with the best run. One seed.
- **M4:** two of six frequencies (Hourly, Daily), chosen because they run in
  minutes; Monthly/Quarterly/Yearly (95% of M4's series) are not tested. The
  Daily statistical models were fit on the last 1,000 points of each series to
  keep the run in minutes (a full-history run was stopped after 41 min); MASE
  still uses the full history for scaling. The mlforecast LightGBM used default
  hyperparameters and capped history; a tuned global model is the obvious next
  step on Hourly.
- **profile_data.py** reads Excel into memory (pandas), and a SQL query result
  into memory too: put a `LIMIT` or aggregation in the query for big tables.
  Its warnings are heuristics, tuned on the datasets above.
- **Not tested here:** GPU (RAPIDS cuDF/cuML, XGBoost on CUDA), PyMC at scale,
  writes back to S3/GCS/Azure, private buckets and Postgres (the code paths are
  the same fsspec/SQLAlchemy calls, exercised here on public S3 and SQLite).

## Verification stamp

Verified **2026-12-15**:

- Environment: qBraid `data-science` (slug `datasc_d7s9sc`, private upload),
  Python 3.12.3, pins in `env/requirements.txt`; relocation test and Jupyter
  kernel test passed.
- Machine: qBraid Lab subscription pod, x86_64, 4 vCPU / 16 GB, of which this
  example used 2 pinned cores (`taskset -c 0,1`, all thread counts 2), shared
  with three other agents.
- Wall time: TPC-H about 1 min (24 s data generation); Adult 49 min for the five
  fixed models + 8 min for nested Optuna; M4 Hourly 7.4 min; M4 Daily 11.9 min;
  NYC taxi profile 34 s. About 78 min in total. Peak RAM 1.95 GB (M4 Daily).
- Cost: **0 credits** (subscription pod only).

## Files

- `tpch_bench.py`, `adult_bench.py`, `m4_bench.py`: the three known-answer benchmarks.
- `profile_data.py`: bring-your-own-data profiler (file, URL, bucket, SQL).
- `fetch_references.py`, `references/`: published reference numbers and how they were built.
- `results/`: JSON results and the NYC taxi profile report.
- `env/requirements.txt` (top-level pins), `env/requirements-lock.txt` (full freeze).
- `run_all.sh`: everything, on two cores.

Third-party data: TPC-H data and answers are generated by DuckDB's `tpch`
extension (TPC-H is a trademark of the TPC; these are not audited TPC results).
Adult (UCI, CC-BY-4.0) and OpenML runs via openml.org. M4 data and scores from
the M4 organisers' repository. NYC TLC trip records (public, NYC Open Data
terms). NOAA GHCN-Daily via the NOAA Open Data Dissemination program.
