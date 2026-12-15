#!/usr/bin/env python3
"""Bring your own data: load a file, URL, bucket object or SQL query and write a
first-look profile (JSON + a self-contained HTML report).

Sources
  local or https:  .csv .tsv .txt .parquet .json .jsonl .xlsx .xls
  object stores:   s3://bucket/key  gs://bucket/key  az://container/blob
                   (credentials come from the environment, e.g. the qBraid Vault
                   exports; pass --anon for public buckets; nothing is printed)
  SQL:             --sql-url 'postgresql+psycopg://...' --query 'select ...'
                   (or any SQLAlchemy URL; put the password in an env var and
                   use --sql-url-env NAME so it never appears on a command line)

DuckDB does the heavy lifting, so files larger than RAM profile fine; pandas only
sees a sample (default 200k rows) for correlations and plots.

    python profile_data.py data.csv --out-dir results/profile_mydata
    python profile_data.py s3://noaa-ghcn-pds/csv/by_year/1800.csv --anon
    python profile_data.py --sql-url sqlite:///shop.db --query "select * from orders"
"""
import argparse, base64, datetime, html, io, json, os, re, sys, time
import duckdb
import numpy as np
import pandas as pd

EXCEL = (".xlsx", ".xlsm", ".xls")


def ext_of(src):
    s = re.sub(r"[?#].*$", "", src.lower())
    for e in (".csv.gz", ".tsv.gz", ".json.gz", ".jsonl.gz"):
        if s.endswith(e):
            return e[:-3]
    return os.path.splitext(s)[1]


def reader(ext, path):
    p = path.replace("'", "''")
    if ext in (".parquet", ".pq"):
        return f"read_parquet('{p}')"
    if ext in (".json", ".jsonl", ".ndjson"):
        return f"read_json_auto('{p}')"
    return f"read_csv_auto('{p}', sample_size=100000)"  # csv/tsv/txt: delimiter is sniffed


def connect(threads, memory):
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{memory}'")
    return con


def load(con, a):
    """Register the source as view `src`; return a short description of how."""
    if a.sql_url or a.sql_url_env:
        import sqlalchemy as sa
        url = a.sql_url or os.environ[a.sql_url_env]
        eng = sa.create_engine(url)
        q = a.query or f"select * from {a.table}"
        df = pd.read_sql(sa.text(q), eng)  # whole result: add LIMIT in the query for huge tables
        con.register("src", df)
        return f"SQL ({eng.dialect.name})"
    src, ext = a.source, ext_of(a.source)
    scheme = src.split("://", 1)[0] if "://" in src else "file"
    if ext in EXCEL:
        import fsspec
        with fsspec.open(src, "rb", **({"anon": True} if a.anon else {})) as f:
            df = pd.read_excel(f, sheet_name=a.sheet or 0)
        con.register("src", df)
        return f"Excel via pandas/openpyxl ({scheme})"
    if scheme in ("s3", "gs", "gcs", "az", "abfs", "abfss"):
        import fsspec
        proto = {"gs": "gcs", "abfss": "abfs"}.get(scheme, scheme)
        kw = {"anon": True} if a.anon and proto in ("s3", "gcs") else {}
        if proto == "gcs" and a.anon:
            kw = {"token": "anon"}
        fs = fsspec.filesystem(proto, **kw)
        con.register_filesystem(fs)
        con.execute(f"create view src as select * from {reader(ext, src)}")
        return f"DuckDB over fsspec ({proto}{', anonymous' if a.anon else ''})"
    con.execute(f"create view src as select * from {reader(ext, src)}")
    return f"DuckDB ({'httpfs' if scheme.startswith('http') else 'local file'})"


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def profile(con, a):
    t0 = time.perf_counter()
    how = load(con, a)
    n = con.execute("select count(*) from src").fetchone()[0]
    summ = con.execute("summarize src").df()
    sample_n = min(n, a.sample)
    df = con.execute(f"select * from src using sample reservoir({sample_n} rows) repeatable (42)"
                     if n > sample_n else "select * from src").df()
    dup = None
    if n <= a.dup_check_rows:
        dup = con.execute("select count(*) - (select count(*) from (select distinct * from src)) "
                          "from src").fetchone()[0]
    cols, warns = [], []
    for _, r in summ.iterrows():
        c = r["column_name"]
        null_pct = float(r["null_percentage"]) if r["null_percentage"] is not None else 0.0
        approx_unique = int(r["approx_unique"]) if pd.notna(r["approx_unique"]) else None
        rec = {"name": c, "type": r["column_type"], "null_pct": round(null_pct, 2),
               "approx_unique": approx_unique}
        for k in ("min", "max", "avg", "std", "q25", "q50", "q75"):
            v = r.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                rec[k] = str(v)
        num = c in df and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        if num and df[c].notna().sum() > 2:
            s = df[c].dropna().astype(float)
            rec["skew"] = round(float(s.skew()), 2)
            rec["zero_pct"] = round(100 * float((s == 0).mean()), 2)
            q1, q3 = np.percentile(s, [25, 75]); iqr = q3 - q1
            rec["outlier_pct_iqr"] = round(100 * float(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean()), 2)
        elif c in df and approx_unique is not None and approx_unique <= 50:
            rec["top"] = {str(k): int(v) for k, v in df[c].value_counts(dropna=False).head(8).items()}
        # warnings an analyst should see first
        if null_pct >= 30:
            warns.append(f"{c}: {null_pct:.0f}% missing")
        if approx_unique is not None and approx_unique <= 1 and null_pct < 100:
            warns.append(f"{c}: constant column")
        if approx_unique and n and approx_unique >= 0.95 * n and not num:
            warns.append(f"{c}: near-unique text, likely an ID (drop from models)")
        if num and "min" in rec and "q25" in rec:
            try:
                if float(rec["min"]) < 0 <= float(rec["q25"]):
                    neg = int(con.execute(f'select count(*) from src where "{c}" < 0').fetchone()[0])
                    rec["negative_rows"] = neg
                    warns.append(f"{c}: {neg:,} negative values in a mostly non-negative column "
                                 "(refunds, sign errors?)")
            except (TypeError, ValueError):
                pass
        if str(r["column_type"]).startswith(("TIMESTAMP", "DATE")):
            # dates far outside the bulk (a 2002 trip in a January 2024 file)
            q = con.execute(
                f'select quantile_cont(epoch("{c}"), [0.25, 0.75]) from src').fetchone()[0]
            if q and None not in q:
                lo, hi = q[0] - 10 * (q[1] - q[0]), q[1] + 10 * (q[1] - q[0])
                odd = int(con.execute(f'select count(*) from src where epoch("{c}") < {lo} '
                                      f'or epoch("{c}") > {hi}').fetchone()[0])
                if odd:
                    rec["out_of_range_rows"] = odd
                    warns.append(f"{c}: {odd:,} dates far outside the bulk "
                                 f"(min {rec.get('min')}, max {rec.get('max')})")
        if 0 < null_pct < 30:
            rec["note"] = "some missing"
        if num and abs(rec.get("skew", 0)) > 5:
            warns.append(f"{c}: heavily skewed (skew {rec['skew']}); consider log or clip")
        if r["column_type"] == "VARCHAR" and c in df:
            s = df[c].dropna().astype(str).head(2000)
            if len(s) and (pd.to_numeric(s.str.replace(",", ""), errors="coerce").notna().mean() > 0.9):
                warns.append(f"{c}: text that is mostly numbers (thousand separators or stray strings?)")
            elif len(s) and pd.to_datetime(s, errors="coerce", format="mixed").notna().mean() > 0.9:
                warns.append(f"{c}: text that parses as dates; cast it")
        cols.append(rec)
    if dup:
        warns.append(f"{dup} fully duplicated rows")
    numcols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_bool_dtype(df[c])][:30]
    corr_pairs = []
    if len(numcols) >= 2:
        cm = df[numcols].corr(method="spearman")
        for i, x in enumerate(numcols):
            for y in numcols[i + 1:]:
                v = cm.loc[x, y]
                if pd.notna(v) and abs(v) >= 0.8:
                    corr_pairs.append({"a": x, "b": y, "spearman": round(float(v), 3)})
        corr_pairs.sort(key=lambda d: -abs(d["spearman"]))
        if corr_pairs:
            warns.append(f"{len(corr_pairs)} numeric pairs with |Spearman| >= 0.8 (leakage or redundancy?)")
    dtcols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    info = {"source": a.source or "(SQL query)", "loaded_via": how, "rows": int(n),
            "columns": len(cols), "sample_rows_used": int(len(df)),
            "duplicate_rows": None if dup is None else int(dup),
            "datetime_columns": dtcols, "warnings": warns, "high_correlations": corr_pairs[:20],
            "column_profiles": cols, "seconds": None,
            "generated": datetime.datetime.now().isoformat(timespec="seconds")}
    info["seconds"] = round(time.perf_counter() - t0, 2)
    return info, df, numcols, dtcols


def report_html(info, df, numcols, dtcols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = []
    show = numcols[:12]
    if show:
        k = len(show); nc = min(4, k); nr = (k + nc - 1) // nc
        fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.4 * nr), squeeze=False)
        for ax, c in zip(axs.flat, show):
            s = df[c].dropna()
            ax.hist(s, bins=40, color="#3b6ea5")
            ax.set_title(c, fontsize=9); ax.tick_params(labelsize=7)
        for ax in list(axs.flat)[k:]:
            ax.axis("off")
        imgs.append(("Distributions (sample)", fig_png(fig)))
    if len(numcols) >= 2:
        cm = df[numcols[:20]].corr(method="spearman")
        fig, ax = plt.subplots(figsize=(0.45 * len(cm) + 2, 0.45 * len(cm) + 1.5))
        im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.columns, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.7)
        imgs.append(("Spearman correlation (sample)", fig_png(fig)))
    if dtcols and numcols:
        t = dtcols[0]
        s = df[[t]].dropna().set_index(t).sort_index()
        s = s.assign(rows=1)["rows"].resample(_rule(s.index)).sum()
        fig, ax = plt.subplots(figsize=(9, 2.4))
        ax.plot(s.index, s.values, color="#3b6ea5"); ax.set_title(f"rows over {t} (sample)", fontsize=9)
        imgs.append((f"Volume over time ({t})", fig_png(fig)))
    e = html.escape
    rows = "".join(
        f"<tr><td>{e(c['name'])}</td><td>{e(c['type'])}</td><td>{c['null_pct']}</td>"
        f"<td>{c.get('approx_unique', '')}</td><td>{e(str(c.get('min', '')))[:24]}</td>"
        f"<td>{e(str(c.get('q50', '')))[:24]}</td><td>{e(str(c.get('max', '')))[:24]}</td>"
        f"<td>{e(', '.join(f'{k}: {v}' for k, v in list(c.get('top', {}).items())[:4]))[:80]}</td></tr>"
        for c in info["column_profiles"])
    warn = "".join(f"<li>{e(w)}</li>" for w in info["warnings"]) or "<li>none</li>"
    head = df.head(10).to_html(index=False, border=0, classes="t")
    pics = "".join(f"<h2>{e(t)}</h2><img src='data:image/png;base64,{b}'/>" for t, b in imgs)
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Data profile</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;max-width:1200px;color:#222}}
table{{border-collapse:collapse;font-size:12px}}td,th{{border-bottom:1px solid #ddd;padding:3px 8px;text-align:left}}
.k{{display:inline-block;margin:0 18px 8px 0}}.k b{{font-size:20px;display:block}}
@media (prefers-color-scheme: dark){{body{{background:#161616;color:#ddd}}td,th{{border-color:#333}}}}
img{{max-width:100%}}</style></head><body>
<h1>First look: {e(info['source'])}</h1>
<div><span class='k'><b>{info['rows']:,}</b>rows</span><span class='k'><b>{info['columns']}</b>columns</span>
<span class='k'><b>{info['duplicate_rows'] if info['duplicate_rows'] is not None else 'n/a'}</b>duplicate rows</span>
<span class='k'><b>{info['seconds']} s</b>profile time</span></div>
<p>Loaded via {e(info['loaded_via'])}; plots and correlations use {info['sample_rows_used']:,} sampled rows.</p>
<h2>Check these first</h2><ul>{warn}</ul>
<h2>Columns</h2><table><tr><th>column</th><th>type</th><th>null %</th><th>~distinct</th><th>min</th><th>median</th><th>max</th><th>top values</th></tr>{rows}</table>
{pics}<h2>First rows</h2>{head}</body></html>"""


def _rule(idx):
    span = (idx.max() - idx.min()).days if len(idx) else 0
    return "h" if span <= 3 else "D" if span <= 400 else "W" if span <= 3000 else "MS"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="path, URL, s3:// gs:// az:// object")
    ap.add_argument("--anon", action="store_true", help="public bucket, no credentials")
    ap.add_argument("--sheet", default=None, help="Excel sheet name")
    ap.add_argument("--sql-url", default=None, help="SQLAlchemy URL (avoid passwords here)")
    ap.add_argument("--sql-url-env", default=None, help="env var holding the SQLAlchemy URL")
    ap.add_argument("--query", default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory", default="3GB")
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--dup-check-rows", type=int, default=20_000_000)
    ap.add_argument("--out-dir", default="results/profile")
    a = ap.parse_args()
    if not (a.source or a.sql_url or a.sql_url_env):
        ap.error("give a source path/URL or --sql-url/--sql-url-env")
    con = connect(a.threads, a.memory)
    info, df, numcols, dtcols = profile(con, a)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(info, open(os.path.join(a.out_dir, "profile.json"), "w"), indent=1, default=str)
    with open(os.path.join(a.out_dir, "report.html"), "w") as f:
        f.write(report_html(info, df, numcols, dtcols))
    print(f"{info['rows']:,} rows x {info['columns']} cols via {info['loaded_via']} "
          f"in {info['seconds']} s; {len(info['warnings'])} warnings -> {a.out_dir}/report.html")
    for w in info["warnings"][:15]:
        print("  -", w)


if __name__ == "__main__":
    main()
