#!/usr/bin/env python3
"""Tabular ML vs a published leaderboard: OpenML task 7592 (Adult census income).

Uses OpenML's own 10-fold stratified splits for task 7592, so the AUC is
directly comparable with the 13,000+ runs uploaded to that task
(references/openml_adult_7592.json, built by fetch_references.py).

Models: logistic regression (baseline), scikit-learn HistGradientBoosting,
LightGBM, XGBoost, CatBoost with fixed hyperparameters, and LightGBM tuned
with Optuna *inside* each fold's training data (nested, no test leakage).

    python adult_bench.py --threads 2 --trials 25 --out results/adult_auc.json
"""
import argparse, json, os, time, urllib.request
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score

SPLITS = "https://openml.org/api_splits/get/7592/Task_7592_splits.arff"


def load(cache):
    d = fetch_openml(data_id=1590, as_frame=True, data_home=cache)
    X = d.data.copy()
    y = (d.target.astype(str) == ">50K").astype(int).to_numpy()
    path = os.path.join(cache, "Task_7592_splits.arff")
    if not os.path.exists(path):
        urllib.request.urlretrieve(SPLITS, path)
    rows = []
    with open(path) as f:
        data = False
        for line in f:
            line = line.strip()
            if not line:
                continue
            if data:
                t, rid, rep, fold = line.split(",")
                rows.append((t, int(rid), int(rep), int(fold)))
            elif line.upper() == "@DATA":
                data = True
    sp = pd.DataFrame(rows, columns=["type", "rowid", "repeat", "fold"])
    folds = []
    for k in sorted(sp.fold.unique()):
        s = sp[(sp.fold == k) & (sp.repeat == 0)]
        folds.append((s[s.type == "TRAIN"].rowid.to_numpy(), s[s.type == "TEST"].rowid.to_numpy()))
    return X, y, folds


def m_logreg(threads):
    from sklearn.compose import make_column_transformer, make_column_selector as sel
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    ct = make_column_transformer(
        (make_pipeline(SimpleImputer(), StandardScaler()), sel(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
         sel(dtype_include="category")))
    return lambda Xtr, ytr: make_pipeline(ct, LogisticRegression(max_iter=2000)).fit(Xtr, ytr)


def m_hgb(threads):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return lambda Xtr, ytr: HistGradientBoostingClassifier(
        categorical_features="from_dtype", learning_rate=0.05, max_iter=600,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
        random_state=0).fit(Xtr, ytr)


LGB_FIXED = dict(n_estimators=4000, learning_rate=0.02, num_leaves=31, min_child_samples=20,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                 cat_smooth=10, verbose=-1, random_state=0)


def _lgb_fit(params, Xtr, ytr, threads):
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=0)
    m = lgb.LGBMClassifier(n_jobs=threads, **params)
    m.fit(Xa, ya, eval_X=(Xv,), eval_y=(yv,), eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    best = m.best_iteration_ or params["n_estimators"]
    # refit on the whole training fold with the early-stopped size
    return lgb.LGBMClassifier(n_jobs=threads, **{**params, "n_estimators": best}).fit(Xtr, ytr)


def m_lgb(threads):
    return lambda Xtr, ytr: _lgb_fit(LGB_FIXED, Xtr, ytr, threads)


def m_xgb(threads):
    import xgboost as xgb
    from sklearn.model_selection import train_test_split

    def fit(Xtr, ytr):
        Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=0)
        p = dict(n_estimators=4000, learning_rate=0.02, max_depth=6, subsample=0.8,
                 colsample_bytree=0.7, min_child_weight=1, tree_method="hist",
                 enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                 n_jobs=threads, random_state=0)
        m = xgb.XGBClassifier(early_stopping_rounds=200, **p).fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
        return xgb.XGBClassifier(**{**p, "n_estimators": m.best_iteration + 1}).fit(Xtr, ytr)
    return fit


def m_cat(threads):
    from catboost import CatBoostClassifier
    from sklearn.model_selection import train_test_split

    def fit(Xtr, ytr):
        cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
        Xs = Xtr.copy()
        for c in cats:
            Xs[c] = Xs[c].astype(str)
        Xa, Xv, ya, yv = train_test_split(Xs, ytr, test_size=0.1, stratify=ytr, random_state=0)
        m = CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=6, eval_metric="AUC",
                               od_type="Iter", od_wait=200, thread_count=threads,
                               random_seed=0, verbose=False, cat_features=cats,
                               allow_writing_files=False)
        m.fit(Xa, ya, eval_set=(Xv, yv))
        n = m.get_best_iteration() + 1
        full = CatBoostClassifier(iterations=n, learning_rate=0.05, depth=6, thread_count=threads,
                                  random_seed=0, verbose=False, cat_features=cats,
                               allow_writing_files=False).fit(Xs, ytr)

        class Wrap:
            def predict_proba(self, X):
                X = X.copy()
                for c in cats:
                    X[c] = X[c].astype(str)
                return full.predict_proba(X)
        return Wrap()
    return fit


def m_lgb_optuna(threads, trials):
    import optuna, lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def fit(Xtr, ytr):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=1).split(Xtr, ytr))

        def obj(t):
            p = dict(learning_rate=0.05, n_estimators=2000, verbose=-1, random_state=0,
                     num_leaves=t.suggest_int("num_leaves", 8, 128, log=True),
                     min_child_samples=t.suggest_int("min_child_samples", 5, 200, log=True),
                     subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                     colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                     reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                     cat_smooth=t.suggest_float("cat_smooth", 1, 100, log=True),
                     min_data_per_group=t.suggest_int("min_data_per_group", 10, 200, log=True))
            s, its = [], []
            for a, b in inner:
                m = lgb.LGBMClassifier(n_jobs=threads, **p)
                m.fit(Xtr.iloc[a], ytr[a], eval_X=(Xtr.iloc[b],), eval_y=(ytr[b],), eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
                s.append(m.best_score_["valid_0"]["auc"]); its.append(m.best_iteration_)
            t.set_user_attr("n", int(np.mean(its) * 1.1))
            return float(np.mean(s))
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(obj, n_trials=trials)
        bp = {**st.best_params, "learning_rate": 0.05, "subsample_freq": 1, "verbose": -1,
              "random_state": 0, "n_estimators": st.best_trial.user_attrs["n"]}
        return lgb.LGBMClassifier(n_jobs=threads, **bp).fit(Xtr, ytr)
    return fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--trials", type=int, default=25, help="Optuna trials per fold (0 = skip)")
    ap.add_argument("--models", default="logreg,hgb,lightgbm,xgboost,catboost,lightgbm_optuna")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/ose-data-science/openml"))
    ap.add_argument("--ref", default="references/openml_adult_7592.json")
    ap.add_argument("--out", default="results/adult_auc.json")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    X, y, folds = load(a.cache)
    makers = {"logreg": lambda: m_logreg(a.threads), "hgb": lambda: m_hgb(a.threads),
              "lightgbm": lambda: m_lgb(a.threads), "xgboost": lambda: m_xgb(a.threads),
              "catboost": lambda: m_cat(a.threads),
              "lightgbm_optuna": lambda: m_lgb_optuna(a.threads, a.trials)}
    ref = json.load(open(a.ref)) if os.path.exists(a.ref) else {}
    out = {"task": "OpenML 7592 adult, 10-fold CV (OpenML splits)", "n_rows": len(y),
           "positive_rate": float(y.mean()), "threads": a.threads, "models": {}}
    if os.path.exists(a.out):  # keep earlier models when re-running a subset
        out["models"] = json.load(open(a.out)).get("models", {})
    for name in a.models.split(","):
        if name == "lightgbm_optuna" and a.trials == 0:
            continue
        fit = makers[name]()
        pred = np.zeros(len(y)); fold_auc = []; t0 = time.perf_counter()
        for tr, te in folds:
            m = fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            pred[te] = p
            fold_auc.append(roc_auc_score(y[te], p))
        rec = {"auc_pooled": round(float(roc_auc_score(y, pred)), 5),
               "auc_fold_mean": round(float(np.mean(fold_auc)), 5),
               "auc_fold_std": round(float(np.std(fold_auc)), 5),
               "seconds": round(time.perf_counter() - t0, 1)}
        if name == "lightgbm_optuna":
            rec["trials_per_fold"] = a.trials
        out["models"][name] = rec
        print(name, rec, flush=True)
    if ref:
        out["bar"] = {"openml_top10pct_auc": ref["p90_top10pct_bar"], "openml_best_auc": ref["best"],
                      "openml_runs": ref["n_runs"], "retrieved": ref["retrieved"]}
        best = max(out["models"].items(), key=lambda kv: kv[1]["auc_pooled"])
        out["best_model"] = best[0]
        out["verdict"] = ("reached" if best[1]["auc_pooled"] >= ref["p90_top10pct_bar"]
                          else "not reached")
        out["gap_to_openml_best"] = round(ref["best"] - best[1]["auc_pooled"], 5)
        print("best", best[0], best[1]["auc_pooled"], "bar", round(ref["p90_top10pct_bar"], 4),
              "OpenML best", round(ref["best"], 4), out["verdict"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
