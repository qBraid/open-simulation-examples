"""Shared helpers for the classic FE anchors: gmsh mesh -> arrays, CalculiX
input/run/output, and a tiny JSON writer.

Node ordering: gmsh's second-order triangle (tri6), serendipity quad (quad8)
and tet10 differ from Abaqus/CalculiX only for tet10, where gmsh numbers the
last two mid-edge nodes the other way round (meshio uses the same permutation).
"""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results" / "anchors"
RUNS = Path(os.environ.get("ANCHOR_RUNS", "/tmp/fea-anchor-runs"))

# gmsh element type -> (CalculiX type for the solid, permutation gmsh -> Abaqus)
GMSH_TO_CCX = {
    9: ("CPS6", list(range(6))),           # 6-node triangle
    16: ("CPS8", list(range(8))),          # 8-node quad (serendipity)
    11: ("C3D10", [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]),  # 10-node tet
}
# CalculiX face numbering by element corner nodes (1-based in the manual, 0-based here).
# 2D plane elements: face k is edge k (P1 = edge 1-2, as in Abaqus). Getting this
# wrong (3.. for the edges, as for the expanded 3D brick) loads the wrong edges silently.
FACES = {
    "CPS6": {1: (0, 1), 2: (1, 2), 3: (2, 0)},
    "CPS8": {1: (0, 1), 2: (1, 2), 3: (2, 3), 4: (3, 0)},
    "C3D10": {1: (0, 1, 2), 2: (0, 3, 1), 3: (1, 3, 2), 4: (2, 3, 0)},
}


def gmsh_volume_mesh(gmsh, dim):
    """Nodes (n, 3) and the highest-order cells of dimension `dim` as (ccx type, conn 0-based)."""
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, xyz = tags[order], xyz.reshape(-1, 3)[order]
    idx = {int(t): i for i, t in enumerate(tags)}
    etypes, _, enodes = gmsh.model.mesh.getElements(dim)
    blocks = []
    for et, en in zip(etypes, enodes):
        ccx, perm = GMSH_TO_CCX[int(et)]
        conn = np.array([idx[int(t)] for t in en]).reshape(-1, len(perm))[:, perm]
        blocks.append((ccx, conn))
    return xyz, blocks


def faces_on(blocks, nodeset_mask):
    """(element number 1-based, face label) for every element face whose corner nodes all satisfy the mask."""
    out, eid = [], 0
    for ccx, conn in blocks:
        for row in conn:
            eid += 1
            for lab, corners in FACES[ccx].items():
                if all(nodeset_mask[row[c]] for c in corners):
                    out.append((eid, lab))
    return out


def write_mesh_inp(f, xyz, blocks, two_d=False):
    f.write("*NODE, NSET=NALL\n")
    for i, p in enumerate(xyz, 1):
        f.write(f"{i}, {p[0]:.12g}, {p[1]:.12g}" + ("" if two_d else f", {p[2]:.12g}") + "\n")
    eid = 0
    for ccx, conn in blocks:
        f.write(f"*ELEMENT, TYPE={ccx}, ELSET=EALL\n")
        for row in conn:
            eid += 1
            ids = [str(eid)] + [str(n + 1) for n in row]
            # CalculiX/Abaqus: at most 16 entries per line
            f.write(",\n".join(", ".join(ids[k:k + 16]) for k in range(0, len(ids), 16)) + "\n")


def write_nset(f, name, ids0):
    f.write(f"*NSET, NSET={name}\n")
    ids = [str(i + 1) for i in ids0]
    for k in range(0, len(ids), 16):
        f.write(", ".join(ids[k:k + 16]) + "\n")


def run_ccx(workdir, job, deck):
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{job}.inp").write_text(deck)
    env = dict(os.environ, OMP_NUM_THREADS="1", CCX_NPROC_EQUATION_SOLVER="1", CCX_NPROC_STIFFNESS="1")
    ccx = shutil.which("ccx")
    if ccx is None:
        raise RuntimeError("ccx not on PATH (use the fea environment)")
    t = time.time()
    r = subprocess.run([ccx, "-i", job], cwd=workdir, env=env, capture_output=True, text=True)
    (workdir / f"{job}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or "*ERROR" in r.stdout:
        raise RuntimeError(f"ccx failed in {workdir}: " + "\n".join(l for l in r.stdout.splitlines() if "ERROR" in l)[:2000])
    return time.time() - t


def read_frd(path, block):
    """Last result block named `block` ('DISP', 'STRESS') from a .frd file -> {node: values}."""
    vals, cur, inblk = None, {}, False
    for line in open(path):
        if line.startswith(" -4"):
            inblk = line.split()[1] == block
            cur = {}
        elif inblk and line.startswith(" -1"):
            node = int(line[3:13])
            nums = [float(line[13 + 12 * k:25 + 12 * k]) for k in range((len(line.rstrip("\n")) - 13) // 12)]
            cur[node] = nums
        elif inblk and line.startswith(" -3"):
            vals, inblk = cur, False
    if vals is None:
        raise RuntimeError(f"no {block} block in {path}")
    return vals


def read_frequencies(dat_path):
    """Cycles/time column of the CalculiX eigenvalue table in the .dat file."""
    txt = Path(dat_path).read_text()
    i = txt.index("E I G E N V A L U E   O U T P U T")
    out = []
    for line in txt[i:].splitlines()[4:]:
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            out.append(float(parts[3]))
        elif out and not line.strip():
            break
    return out


def richardson(h, q):
    """Observed order and extrapolated value from the three finest (h, q) pairs (h decreasing)."""
    (h1, q1), (h2, q2), (h3, q3) = list(zip(h, q))[-3:]
    try:
        r = h1 / h2
        p = np.log(abs((q1 - q2) / (q2 - q3))) / np.log(r)
        q_ext = q3 + (q3 - q2) / ((h2 / h3) ** p - 1)
        return float(p), float(q_ext)
    except (ZeroDivisionError, FloatingPointError, ValueError):
        return None, None


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {RESULTS / (name + '.json')}")
