#!/usr/bin/env python3
"""Forecasting vs the published M4 Competition scores (Hourly and Daily, all series).

Data: the official M4 train/test files from github.com/Mcompetitions/M4-methods.
Metrics follow the M4 guide: sMAPE, MASE (in-sample seasonal-naive scaling,
m = 24 hourly, 1 daily), OWA relative to the published Naive2 scores.
The Naive and sNaive rows double as a check of the metric code: they must
reproduce the organisers' numbers.

    python m4_bench.py --freq Hourly --threads 2 --out results/m4_hourly.json
"""
import argparse, json, os, time, urllib.request
import numpy as np, pandas as pd

BASE = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/{}/{}-{}.csv"
CFG = {"Hourly": dict(h=48, m=24, seasons=[24, 168]), "Daily": dict(h=14, m=1, seasons=[7])}


def load(freq, cache):
    os.makedirs(cache, exist_ok=True)
    out = []
    for part, kind in (("Train", "train"), ("Test", "test")):
        p = os.path.join(cache, f"{freq}-{kind}.csv")
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE.format(part, freq, kind), p)
        out.append(pd.read_csv(p, index_col=0))
    return out


def to_long(train):
    rows = []
    for uid, r in train.iterrows():
        v = r.dropna().to_numpy(dtype=float)
        rows.append(pd.DataFrame({"unique_id": uid, "ds": np.arange(1, len(v) + 1), "y": v}))
    return pd.concat(rows, ignore_index=True)


def scores(train, test, fc, m):
    """fc: DataFrame indexed by unique_id with h columns in order."""
    sm, ms = [], []
    for uid in test.index:
        y = test.loc[uid].to_numpy(dtype=float)
        f = fc.loc[uid].to_numpy(dtype=float)
        ins = train.loc[uid].dropna().to_numpy(dtype=float)
        sm.append(np.mean(200 * np.abs(y - f) / (np.abs(y) + np.abs(f))))
        scale = np.mean(np.abs(ins[m:] - ins[:-m]))
        ms.append(np.mean(np.abs(y - f)) / scale)
    return float(np.mean(sm)), float(np.mean(ms))


def wide(fcst_long, col, h):
    f = fcst_long.sort_values(["unique_id", "ds"])
    f = f.assign(step=f.groupby("unique_id").cumcount() + 1)  # ds differs per series
    w = f.pivot(index="unique_id", columns="step", values=col)
    assert w.shape[1] >= h and not w.iloc[:, :h].isna().any().any(), f"missing forecasts in {col}"
    return w.iloc[:, :h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", default="Hourly", choices=list(CFG))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/ose-data-science/m4"))
    ap.add_argument("--ref", default="references/m4_published.json")
    ap.add_argument("--no-ml", action="store_true", help="skip the mlforecast LightGBM model")
    ap.add_argument("--max-history", type=int, default=None,
                    help="fit the statistical models on the last N points of each series "
                         "(MASE still scales by the full history); default: Daily 1000")
    ap.add_argument("--models", default="ets,theta,ces,mstl",
                    help="statistical models besides Naive/sNaive (ets,theta,ces,mstl)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG[a.freq]; h, m = cfg["h"], cfg["m"]
    out_path = a.out or f"results/m4_{a.freq.lower()}.json"

    from statsforecast import StatsForecast
    from statsforecast.models import (Naive, SeasonalNaive, AutoETS, AutoTheta, MSTL,
                                      AutoCES)
    train, test = load(a.freq, a.cache)
    test = test.iloc[:, :h]
    df = to_long(train)
    print(a.freq, "series", len(train), "rows", len(df), flush=True)

    ref = json.load(open(a.ref))["frequencies"][a.freq]
    n2s, n2m = ref["Naive2"]["sMAPE"], ref["Naive2"]["MASE"]
    owa = lambda s, q: 0.5 * (s / n2s + q / n2m)

    models = [Naive(), SeasonalNaive(season_length=m)] if m > 1 else [Naive()]
    sl = m if m > 1 else 1
    pick = set(a.models.split(","))
    models += [M for k, M in (("ets", AutoETS(season_length=sl)), ("theta", AutoTheta(season_length=sl)),
                              ("ces", AutoCES(season_length=sl))) if k in pick]
    if a.freq == "Hourly" and "mstl" in pick:
        models += [MSTL(season_length=cfg["seasons"], trend_forecaster=AutoETS(model="ZZN"),
                        alias="MSTL")]
    res, t0 = {}, time.perf_counter()
    max_hist = a.max_history or {"Daily": 1000}.get(a.freq)
    dfs = df.groupby("unique_id").tail(max_hist) if max_hist else df
    sf = StatsForecast(models=models, freq=1, n_jobs=a.threads)
    fc = sf.forecast(df=dfs, h=h)
    stat_s = time.perf_counter() - t0
    cols = [c for c in fc.columns if c not in ("unique_id", "ds")]
    W = {c: wide(fc, c, h) for c in cols}

    if not a.no_ml:
        import lightgbm as lgb
        from mlforecast import MLForecast
        from mlforecast.target_transforms import LocalStandardScaler
        t1 = time.perf_counter()
        if a.freq == "Hourly":
            lags = list(range(1, 25)) + [48, 72, 96, 120, 144, 168]
        else:
            lags = list(range(1, 15)) + [21, 28]
        mlf = MLForecast(models={"LightGBM": lgb.LGBMRegressor(
                             n_estimators=500, learning_rate=0.05, num_leaves=63,
                             n_jobs=a.threads, verbose=-1, random_state=0)},
                         freq=1, lags=lags, target_transforms=[LocalStandardScaler()],
                         num_threads=a.threads)
        # cap history per series so the global model trains in minutes on 2 cores
        dfm = df.groupby("unique_id").tail(1000 if a.freq == "Hourly" else 300)
        mlf.fit(dfm)
        p = mlf.predict(h)
        W["LightGBM (mlforecast)"] = wide(p, "LightGBM", h)
        res_ml_s = time.perf_counter() - t1
    # simple combinations (the M4 lesson: combinations beat single models)
    stat_models = [c for c in ("AutoETS", "AutoTheta", "CES", "MSTL") if c in W]
    W["Combo: " + "+".join(stat_models)] = sum(W[c] for c in stat_models) / len(stat_models)
    if "LightGBM (mlforecast)" in W:
        pool = stat_models + ["LightGBM (mlforecast)"]
        W["Combo: stats+LightGBM"] = sum(W[c] for c in pool) / len(pool)

    for name, w in W.items():
        s, q = scores(train, test, w.loc[test.index], m)
        res[name] = {"sMAPE": round(s, 3), "MASE": round(q, 3), "OWA": round(owa(s, q), 3)}
        print(f"{name:40s} sMAPE {s:7.3f}  MASE {q:6.3f}  OWA {owa(s, q):6.3f}", flush=True)

    best = min(res.items(), key=lambda kv: kv[1]["OWA"])
    pub = {k: ref[k] for k in ref if isinstance(ref[k], dict)}
    out = {"freq": a.freq, "series": len(train), "horizon": h, "mase_m": m, "threads": a.threads,
           "stat_models_history_cap": max_hist,
           "statsforecast_seconds": round(stat_s, 1),
           "mlforecast_seconds": round(res_ml_s, 1) if not a.no_ml else None,
           "ours": res, "published": pub,
           "bar_top10pct_owa": ref["owa_p10_top10pct_bar"],
           "best_ours": {"model": best[0], **best[1]}}
    bar = ref["owa_p10_top10pct_bar"]
    out["verdict"] = ("reached" if best[1]["OWA"] <= bar
                      else "close" if best[1]["OWA"] <= bar * 1.05 else "not reached")
    print("best", best, "top-10% bar", round(bar, 3), "->", out["verdict"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
