#!/usr/bin/env python3
"""DuckDB TPC-H: all 22 queries, checked against the official answer set, timed.

The answers come from DuckDB's tpch extension (`tpch_answers()`), which ships the
TPC-H reference answers for SF 0.01, 0.1 and 1. A query passes when every row
matches in order; numbers must agree to 1e-6 relative or 0.01 absolute (the
spec rounds money to cents).

    python tpch_bench.py --sf 1 --threads 2 --repeats 3 --out results/tpch_sf1.json
"""
import argparse, json, math, os, platform, statistics, tempfile, time
import duckdb


def norm(v):
    if v is None:
        return ""
    return str(v).strip()


def cell_eq(got, exp):
    g, e = norm(got), norm(exp)
    if g == e:
        return True
    try:
        gf, ef = float(g), float(e)
    except ValueError:
        return False
    return math.isclose(gf, ef, rel_tol=1e-6, abs_tol=0.01)


def parse_answer(text):
    lines = [l for l in text.strip("\n").split("\n")]
    header = lines[0].split("|")
    rows = [l.split("|") for l in lines[1:]]
    return header, rows


def compare(rows, expected):
    if len(rows) != len(expected):
        return False, f"row count {len(rows)} != {len(expected)}"
    for i, (r, e) in enumerate(zip(rows, expected)):
        if len(r) != len(e):
            return False, f"row {i}: {len(r)} cols != {len(e)}"
        for j, (g, x) in enumerate(zip(r, e)):
            if not cell_eq(g, x):
                return False, f"row {i} col {j}: {g!r} != {x!r}"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory", default="3GB")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--db", default=None, help="database file (default: temp dir)")
    ap.add_argument("--out", default="results/tpch_sf1.json")
    a = ap.parse_args()

    db = a.db or os.path.join(tempfile.gettempdir(), f"tpch_sf{a.sf:g}.duckdb")
    con = duckdb.connect(db)
    con.execute(f"SET threads={a.threads}")
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute("INSTALL tpch")  # downloads the extension once into ~/.duckdb/extensions
    con.execute("LOAD tpch")

    have = con.execute(
        "select count(*) from information_schema.tables where table_name='lineitem'"
    ).fetchone()[0]
    t0 = time.perf_counter()
    if not have:
        con.execute(f"CALL dbgen(sf={a.sf})")
    gen_s = time.perf_counter() - t0
    n_line = con.execute("select count(*) from lineitem").fetchone()[0]

    out = {"sf": a.sf, "threads": a.threads, "memory_limit": a.memory,
           "duckdb": duckdb.__version__, "lineitem_rows": n_line,
           "dbgen_seconds": round(gen_s, 2), "queries": []}
    for q in range(1, 23):
        sql = con.execute("select query from tpch_queries() where query_nr=?", [q]).fetchone()[0]
        ans = con.execute(
            "select answer from tpch_answers() where query_nr=? and scale_factor=?", [q, a.sf]
        ).fetchone()
        con.execute(sql).fetchall()  # warm-up
        times = []
        for _ in range(a.repeats):
            t = time.perf_counter()
            rows = con.execute(sql).fetchall()
            times.append(time.perf_counter() - t)
        rec = {"q": q, "median_s": round(statistics.median(times), 4),
               "times_s": [round(x, 4) for x in times], "rows": len(rows)}
        if ans is None:
            rec["check"] = "no reference answer at this scale factor"
        else:
            _, exp = parse_answer(ans[0])
            ok, why = compare(rows, exp)
            rec["pass"] = ok
            if not ok:
                rec["why"] = why
        out["queries"].append(rec)
        print(f"Q{q:02d} {rec['median_s']:8.4f}s rows={len(rows):5d} "
              f"{'PASS' if rec.get('pass') else 'FAIL ' + rec.get('why', rec.get('check', ''))}",
              flush=True)

    med = [r["median_s"] for r in out["queries"]]
    out["passed"] = sum(1 for r in out["queries"] if r.get("pass"))
    out["total_median_s"] = round(sum(med), 3)
    out["geomean_s"] = round(math.exp(sum(math.log(m) for m in med) / len(med)), 4)
    out["machine"] = {"cpu": platform.processor() or platform.machine(),
                      "affinity_cores": len(os.sched_getaffinity(0))}
    print(f"passed {out['passed']}/22, sum of medians {out['total_median_s']} s, "
          f"geomean {out['geomean_s']} s")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
