"""Compare a Palace transmon run against Palace's published regression reference.

Reference: test/data/regression/ref/transmon/transmon_coarse in the Palace
source tree (v0.18.1). This is the same example, mesh and solver settings,
used by Palace's own CI.

Tolerances: eigenfrequency 1e-4 relative; Q, EPR and Q_ext 2e-2 relative
(these depend on small imaginary parts and differ across MPI partitionings and
BLAS builds). The run passes only if every row passes.

Palace v0.20.0 note: its output for this case moved by 1.9e-4 (qubit f) and
1.1e-4 (resonator f) from the v0.18.1 numbers, while the in-tree reference file
was left unchanged (Palace's own CI checks this case at rtol 1e-2). So v0.20.0
fails the 1e-4 frequency check against it by construction. For v0.20.0 compare
with env/ref-v0.20.0 (an independent v0.20.0 build) at the default tolerances,
and with Palace's reference at Palace's CI tolerance (rtol 1e-2).

Usage:  python validate.py <run_postpro> <reference_dir> out.json [reference_label] [rtol]
        (rtol, if given, replaces every tolerance, e.g. 1e-2 for Palace's CI check)
"""

import json
import sys

from derive_hamiltonian import read_csv

TOL = {"f": 1e-4, "Q": 2e-2, "p": 2e-2, "Qext": 2e-2}


def rows(run, ref):
    out = []

    def add(name, a, b, kind, digits):
        rel = abs(a - b) / abs(b)
        out.append({"name": name, "run": f"{a:.{digits}g}", "ref": f"{b:.{digits}g}",
                    "rel": f"{rel:.1e}", "rel_value": rel, "tol": TOL[kind], "pass": rel <= TOL[kind]})

    e1, e0 = read_csv(f"{run}/eig.csv"), read_csv(f"{ref}/eig.csv")
    p1, p0 = read_csv(f"{run}/port-EPR.csv"), read_csv(f"{ref}/port-EPR.csv")
    q1, q0 = read_csv(f"{run}/port-Q.csv"), read_csv(f"{ref}/port-Q.csv")
    labels = {0: "qubit mode", 1: "resonator mode"}
    for m in range(len(e0)):
        add(f"{labels[m]} f (GHz)", e1[m]["Re{f} (GHz)"], e0[m]["Re{f} (GHz)"], "f", 8)
        add(f"{labels[m]} Q", e1[m]["Q"], e0[m]["Q"], "Q", 5)
        add(f"{labels[m]} junction EPR p", p1[m]["p[3]"], p0[m]["p[3]"], "p", 5)
        add(f"{labels[m]} Q_ext port 1", q1[m]["Q_ext[1]"], q0[m]["Q_ext[1]"], "Qext", 4)
    return out


if __name__ == "__main__":
    run, ref, out = sys.argv[1:4]
    label = (sys.argv[4] if len(sys.argv) > 4 else
             "Palace v0.18.1 test/data/regression/ref/transmon/transmon_coarse")
    if len(sys.argv) > 5:
        TOL.update({k: float(sys.argv[5]) for k in TOL})
    r = rows(run, ref)
    ok = all(x["pass"] for x in r)
    worst_f = max(x["rel_value"] for x in r if "f (GHz)" in x["name"])
    res = {"pass": ok, "reference": label,
           "tolerances": TOL, "rows": r,
           "note": (f"{'All' if ok else 'NOT all'} {len(r)} quantities within tolerance. "
                    f"Largest eigenfrequency deviation {worst_f:.1e} relative. "
                    f"Reference: {label}.")}
    json.dump(res, open(out, "w"), indent=2)
    for x in r:
        print(f"{'PASS' if x['pass'] else 'FAIL'}  {x['name']:<32} run {x['run']:>14}  ref {x['ref']:>14}  rel {x['rel']}")
    print("VALIDATION", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)
