#!/usr/bin/env python3
"""Rebuild the published bars used by the benchmarks, from their public sources.

- OpenML task 7592 (Adult, 10-fold CV): every uploaded run's AUC, via the OpenML
  REST API -> references/openml_adult_7592.json (percentiles, best runs).
- M4 Competition: `Evaluation and Ranks.xlsx` from github.com/Mcompetitions/M4-methods
  (the organisers' official scores) -> references/m4_published.json (Hourly, Daily).

Both downloads are data only; nothing from them is executed.
"""
import argparse, datetime, io, json, os, urllib.request
import numpy as np

OPENML = ("https://www.openml.org/api/v1/json/evaluation/list/function/"
          "area_under_roc_curve/task/7592/limit/1000/offset/{}")
M4_XLSX = ("https://github.com/Mcompetitions/M4-methods/raw/master/"
           "Evaluation%20and%20Ranks.xlsx")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ose-data-science-bench"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def openml_adult(outdir):
    ev, off = [], 0
    while True:
        try:
            page = json.loads(get(OPENML.format(off)))
        except urllib.error.HTTPError:  # 412 = no more results
            break
        rows = page.get("evaluations", {}).get("evaluation", [])
        if not rows:
            break
        ev += rows
        off += 1000
    vals = np.array([float(e["value"]) for e in ev])
    ev.sort(key=lambda e: -float(e["value"]))
    best_by_flow = {}
    for e in ev:
        k = e["flow_name"].split("(")[0]
        best_by_flow.setdefault(k, (float(e["value"]), e["run_id"]))
    out = {
        "source": "OpenML task 7592 (adult, 10-fold stratified CV), area_under_roc_curve, all runs",
        "url": "https://www.openml.org/t/7592",
        "retrieved": datetime.date.today().isoformat(),
        "n_runs": len(ev),
        "best": float(vals.max()),
        "best_run": ev[0]["run_id"],
        "p50": float(np.percentile(vals, 50)),
        "p90_top10pct_bar": float(np.percentile(vals, 90)),
        "p99": float(np.percentile(vals, 99)),
        "best_by_flow_top10": [
            {"flow": k, "auc": v, "run_id": r}
            for k, (v, r) in sorted(best_by_flow.items(), key=lambda t: -t[1][0])[:10]],
    }
    json.dump(out, open(os.path.join(outdir, "openml_adult_7592.json"), "w"), indent=1)
    print("OpenML adult:", {k: out[k] for k in ("n_runs", "best", "p90_top10pct_bar")})


def m4(outdir):
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(get(M4_XLSX)), read_only=True, data_only=True)
    rows = list(wb["Point Forecasts-Frequency"].iter_rows(values_only=True))
    hdr = rows[1]
    col = {("sMAPE", f): 1 + i for i, f in enumerate(hdr[1:8])}
    col.update({("MASE", f): 8 + i for i, f in enumerate(hdr[8:15])})
    col.update({("OWA", f): 15 + i for i, f in enumerate(hdr[15:22])})
    names = {118: "Smyl (winner, ES-RNN)", 245: "Montero-Manso et al. (2nd, FFORMA)",
             237: "Pawlikowski et al. (3rd)", 238: "Doornik, Hendry & Castle"}
    bench = ["Naive2", "sNaive", "SES", "Theta", "Com", "ETS", "ARIMA"]
    out = {"source": "M4 Competition official scores, Evaluation and Ranks.xlsx "
                     "(Makridakis, Spiliotis & Assimakopoulos, IJF 36(1), 2020)",
           "url": "https://github.com/Mcompetitions/M4-methods",
           "retrieved": datetime.date.today().isoformat(), "frequencies": {}}
    for f in ("Hourly", "Daily"):
        d, subs = {}, []
        for r in rows[2:]:
            if r[0] is None or not isinstance(r[col[("OWA", f)]], (int, float)):
                continue
            rec = {m: r[col[(m, f)]] for m in ("sMAPE", "MASE", "OWA")}
            if r[0] in bench:
                d[r[0] if r[0] != "Com" else "Comb"] = rec
            elif isinstance(r[0], int):
                subs.append((r[0], rec))
                if r[0] in names:
                    d[names[r[0]]] = rec
        owas = np.array([s[1]["OWA"] for s in subs])
        best = min(subs, key=lambda s: s[1]["OWA"])
        d["best_submission"] = {"user_id": best[0], **best[1]}
        d["submissions"] = len(subs)
        d["owa_p10_top10pct_bar"] = float(np.percentile(owas, 10))
        out["frequencies"][f] = d
        print("M4", f, "top-10% OWA bar", round(d["owa_p10_top10pct_bar"], 3),
              "best", best)
    json.dump(out, open(os.path.join(outdir, "m4_published.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="references")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    openml_adult(a.outdir)
    m4(a.outdir)
