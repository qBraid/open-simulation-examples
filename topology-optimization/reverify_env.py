"""Re-verify the top88/top3d ports inside a (new) environment against the stored
reference-code results, without rerunning Octave.

The reference compliances and full per-iteration histories come from the
published codes run unmodified in Octave 10.3 (logs/ref_*.log, parsed into
results/benchmarks.json by compare.py). This script reruns the Python ports in
the current interpreter and checks: final compliance within 1 % of the
reference, and the per-iteration compliance history at matched iterations.

Usage: python reverify_env.py [--skip-slow]    (writes results/env_reverify.json)
--skip-slow drops top88_mbb_300x100_ft2 (46 min; its reference hit the compute cap).

       python reverify_env.py --fresh-octave LOGDIR OUTDIR
compares a fresh Octave run of the reference codes (LOGDIR/oct_{cant,mbb60,top3d}.log,
designs in OUTDIR) with the stored reference histories and the stored Python designs,
and adds the result to results/env_reverify.json under "_fresh_octave".
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from topopt import top3d, top88

ROOT = Path(__file__).parent
RES = ROOT / "results"
BAR_PCT = 1.0

CASES = {
    "top88_mbb_60x20_ft1": lambda: top88(60, 20, 0.5, 3.0, 2.4, 1, bc="mbb"),
    "top88_mbb_150x50_ft1": lambda: top88(150, 50, 0.5, 3.0, 6.0, 1, bc="mbb"),
    "top88_mbb_300x100_ft1": lambda: top88(300, 100, 0.5, 3.0, 16.0, 1, bc="mbb"),
    "top88_mbb_60x20_ft2": lambda: top88(60, 20, 0.5, 3.0, 2.4, 2, bc="mbb"),
    "top88_mbb_150x50_ft2": lambda: top88(150, 50, 0.5, 3.0, 6.0, 2, bc="mbb"),
    "top88_mbb_300x100_ft2": lambda: top88(300, 100, 0.5, 3.0, 16.0, 2, bc="mbb"),
    "top88_cant_32x20_ft1": lambda: top88(32, 20, 0.4, 3.0, 1.2, 1, bc="cantilever"),
    "top88_cant_32x20_ft2": lambda: top88(32, 20, 0.4, 3.0, 1.2, 2, bc="cantilever"),
    "top3d_60x20x4": lambda: top3d(60, 20, 4, 0.3, 3.0, 1.5),
    "top3d_60x20x4_200it": lambda: top3d(60, 20, 4, 0.3, 3.0, 1.5, tolx=0.0, maxloop=200),
}


def main(skip_slow):
    bench = json.loads((RES / "benchmarks.json").read_text())
    import numpy, scipy, sksparse
    out = {"_meta": {
        "python": platform.python_version(), "executable": sys.executable,
        "numpy": numpy.__version__, "scipy": scipy.__version__,
        "scikit_sparse": getattr(sksparse, "__version__", "?"),
        "reference": "stored Octave 10.3 runs of the published top88.m/top3d.m (results/benchmarks.json, logs/ref_*.log); Octave not rerun",
        "bar_pct": BAR_PCT, "date": time.strftime("%Y-%m-%d")}}
    for name, run in CASES.items():
        if skip_slow and name == "top88_mbb_300x100_ft2":
            continue
        ref = bench[name]
        t = time.time()
        res = run()
        sec = time.time() - t
        hist = np.array([h[1] for h in res["hist"]])
        rh = np.array(ref["reference_history"])
        m = min(len(hist), len(rh))
        hist_diff = float(np.max(np.abs(hist[:m] - rh[:m]) / rh[:m]) * 100)
        if ref.get("compliance_reference") is not None:
            target = ref["compliance_reference"]
            got = res["c"]
            note = "final compliance"
        else:  # reference stopped by its compute cap: compare at the last common iteration
            target, got = float(rh[m - 1]), float(hist[m - 1])
            note = f"compliance at iteration {m} (reference capped)"
        err = (got - target) / target * 100
        out[name] = {"target": target, "got": got, "err_pct": err, "compared": note,
                     "iterations": res["iters"], "iterations_reference": len(rh),
                     "max_history_diff_pct_matched_iters": hist_diff, "matched_iters": m,
                     "seconds": round(sec, 1), "verdict": "PASS" if abs(err) < BAR_PCT else "FAIL"}
        print(f"{name}: got {got:.4f} ref {target:.4f} err {err:+.2e} % hist<= {hist_diff:.1e} % "
              f"its {res['iters']}/{len(rh)} {sec:.0f}s {out[name]['verdict']}", flush=True)
    (RES / "env_reverify.json").write_text(json.dumps(out, indent=1))


FRESH = [  # (case, fresh log, order inside it, design file)
    ("top88_cant_32x20_ft1", "oct_cant.log", 0, "ref_top88_cant_32x20_ft1.txt"),
    ("top88_cant_32x20_ft2", "oct_cant.log", 1, "ref_top88_cant_32x20_ft2.txt"),
    ("top88_mbb_60x20_ft1", "oct_mbb60.log", 0, "ref_top88_mbb_60x20_ft1.txt"),
    ("top88_mbb_60x20_ft2", "oct_mbb60.log", 1, "ref_top88_mbb_60x20_ft2.txt"),
    ("top3d_60x20x4_200it", "oct_top3d.log", 0, "ref_top3d_60x20x4.txt"),
]


def fresh_octave(logdir, outdir, octave_version):
    import re
    it = re.compile(r"It\.:\s*(\d+)\s+Obj\.:\s*([-\d.eE+]+)")
    bench = json.loads((RES / "benchmarks.json").read_text())
    path = RES / "env_reverify.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    fresh = {"octave": octave_version, "note": "published codes refetched and rerun unmodified (plotting removed)"}
    runs = {}
    for name, log, order, design in FRESH:
        f = Path(logdir) / log
        if not f.exists():
            continue
        if log not in runs:
            runs[log], cur = [], None
            for line in f.read_text().splitlines():
                m = it.search(line)
                if m:
                    if int(m[1]) == 1:
                        cur = []; runs[log].append(cur)
                    cur.append(float(m[2]))
        if order >= len(runs[log]):
            continue
        h = np.array(runs[log][order])
        stored = np.array(bench[name]["reference_history"])
        m = min(len(h), len(stored))
        x_py = np.load(RES / f"py_{name}.npz")["x"]
        x_ref = np.loadtxt(Path(outdir) / design, delimiter=",")
        if name.startswith("top3d"):
            x_ref = x_ref.reshape(x_py.shape, order="F")
        port = bench[name]["compliance_python"]
        fresh[name] = {"compliance_fresh": float(h[-1]), "compliance_stored": float(stored[-1]),
                       "iterations_fresh": len(h), "iterations_stored": len(stored),
                       "max_history_diff_vs_stored_pct": float(np.max(np.abs(h[:m] - stored[:m]) / stored[:m]) * 100),
                       "port_vs_fresh_pct": (port - h[-1]) / h[-1] * 100,
                       "layout_max_abs_diff_port_vs_fresh": float(np.abs(x_py - x_ref).max()),
                       "verdict": "PASS" if abs((port - h[-1]) / h[-1] * 100) < BAR_PCT else "FAIL"}
        print(name, fresh[name], flush=True)
    out["_fresh_octave"] = fresh
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--fresh-octave" in sys.argv:
        i = sys.argv.index("--fresh-octave")
        fresh_octave(sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3] if len(sys.argv) > i + 3 else "?")
    else:
        main("--skip-slow" in sys.argv)
