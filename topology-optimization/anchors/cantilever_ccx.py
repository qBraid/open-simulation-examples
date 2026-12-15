"""Steel cantilever in CalculiX: static tip deflection and first bending frequency
against beam theory.

Beam: L = 1 m, square 50 x 50 mm (L/h = 20), E = 210 GPa, nu = 0.3, rho = 7850 kg/m^3,
fully clamped at x = 0. Static: 1 kN transverse tip load as a uniform shear traction on
the tip face (consistent nodal loads). Mesh: gmsh quadratic tetrahedra (C3D10), refined
four times.

References (all closed form or a converged 1D solve of the stated theory):
  * Euler-Bernoulli tip deflection P L^3 / (3 E I); first frequency
    f1 = (1.87510407^2 / 2 pi) sqrt(E I / (rho A L^4))  [Blevins, Formulas for Natural
    Frequency and Mode Shape (1979), Table 8-1]
  * Timoshenko: deflection adds P L / (kappa G A) with Cowper's kappa = 10(1+nu)/(12+11nu)
    [Cowper, J. Appl. Mech. 33 (1966) 335]; frequency from a 1D Timoshenko beam
    (shear + rotary inertia) solved with 4000 elements (converged to < 1e-6).
The 3D clamp restrains the section (no warping or Poisson contraction at the root),
which beam theory ignores, so the 3D answer sits slightly stiffer: bar 1 % vs Timoshenko.
Usage: python cantilever_ccx.py   (writes results/anchors/cantilever_ccx.json)
"""
import gmsh
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import common

L, B, HH = 1.0, 0.05, 0.05
E, NU, RHO, P = 210e9, 0.3, 7850.0, 1000.0
A, I = B * HH, B * HH**3 / 12
G = E / (2 * (1 + NU))
KAPPA = 10 * (1 + NU) / (12 + 11 * NU)
H = [0.025, 0.0167, 0.0125, 0.01]

D_EB = P * L**3 / (3 * E * I)
D_TIM = D_EB + P * L / (KAPPA * G * A)
F_EB = 1.87510407**2 / (2 * np.pi) * np.sqrt(E * I / (RHO * A * L**4))


def timoshenko_f1(ne=4000):
    """First frequency of a clamped-free Timoshenko beam: linear elements, one-point
    (reduced) shear integration, consistent mass with rotary inertia."""
    le = L / ne
    nd = 2 * (ne + 1)
    rows, cols, kv, mv = [], [], [], []
    for e in range(ne):
        dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]  # w1, th1, w2, th2
        kb = E * I / le * np.array([[0, 0, 0, 0], [0, 1, 0, -1], [0, 0, 0, 0], [0, -1, 0, 1]])
        bs = np.array([-1 / le, -0.5, 1 / le, -0.5])  # gamma = w' - theta at midpoint
        ks = KAPPA * G * A * le * np.outer(bs, bs)
        mw = RHO * A * le / 6 * np.array([[2, 1], [1, 2]])
        mt = RHO * I * le / 6 * np.array([[2, 1], [1, 2]])
        m = np.zeros((4, 4)); m[np.ix_([0, 2], [0, 2])] = mw; m[np.ix_([1, 3], [1, 3])] = mt
        k = kb + ks
        for a in range(4):
            for b in range(4):
                rows.append(dofs[a]); cols.append(dofs[b]); kv.append(k[a, b]); mv.append(m[a, b])
    K = sp.csc_matrix((kv, (rows, cols)), shape=(nd, nd))[2:, 2:]
    M = sp.csc_matrix((mv, (rows, cols)), shape=(nd, nd))[2:, 2:]
    w2 = eigsh(K, k=1, M=M, sigma=0, which="LM", return_eigenvectors=False)
    return float(np.sqrt(w2[0]) / (2 * np.pi))


def mesh(h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("beam")
    gmsh.model.occ.addBox(0, 0, 0, L, HH, B)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [1], 1)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)
    xyz, blocks = common.gmsh_volume_mesh(gmsh, 3)
    gmsh.finalize()
    return xyz, blocks


def tip_loads(xyz, blocks):
    """Consistent nodal loads of a uniform shear traction on the tip face (tri6 faces:
    corners get 0, each mid-edge node A/3)."""
    tip = np.abs(xyz[:, 0] - L) < 1e-9
    f = np.zeros(len(xyz))
    for _, conn in blocks:
        for row in conn:
            for corners, mids in (((0, 1, 2), (4, 5, 6)), ((0, 3, 1), (7, 8, 4)),
                                  ((1, 3, 2), (8, 9, 5)), ((2, 3, 0), (9, 7, 6))):
                if all(tip[row[c]] for c in corners):
                    p = xyz[row[list(corners)]]
                    area = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
                    for m in mids:
                        f[row[m]] += area / 3
    f *= P / f.sum()
    return f


def solve(h):
    xyz, blocks = mesh(h)
    f = tip_loads(xyz, blocks)
    loaded = np.nonzero(f)[0]
    wd = common.RUNS / f"cant_h{h}"
    wd.mkdir(parents=True, exist_ok=True)
    with open(wd / "mesh.inp", "w") as fh:
        common.write_mesh_inp(fh, xyz, blocks)
        common.write_nset(fh, "NFIX", np.where(np.abs(xyz[:, 0]) < 1e-9)[0])
    mat = f"""*INCLUDE, INPUT=mesh.inp
*MATERIAL, NAME=STEEL
*ELASTIC
{E}, {NU}
*DENSITY
{RHO}
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*BOUNDARY
NFIX, 1, 3
"""
    cload = "".join(f"{n + 1}, 2, {-f[n]:.12g}\n" for n in loaded)
    t_s = common.run_ccx(wd, "static", mat + f"*STEP\n*STATIC\n*CLOAD\n{cload}*NODE FILE\nU\n*END STEP\n")
    U = common.read_frd(wd / "static.frd", "DISP")
    defl = -sum(f[n] * U[n + 1][1] for n in loaded) / P  # work-conjugate tip deflection
    t_m = common.run_ccx(wd, "modal", mat + "*STEP\n*FREQUENCY\n4\n*NODE FILE\nU\n*END STEP\n")
    freqs = common.read_frequencies(wd / "modal.dat")
    return defl, freqs, 3 * len(xyz), t_s, t_m


def main():
    f_tim = timoshenko_f1()
    rows = []
    for h in H:
        d, fr, ndof, ts, tm = solve(h)
        rows.append(dict(h=h, dofs=ndof, tip_deflection_m=d, freqs_hz=fr, static_s=round(ts, 1), modal_s=round(tm, 1)))
        print(f"h={h}: dofs {ndof}, tip {d * 1e3:.5f} mm, f {', '.join(f'{x:.3f}' for x in fr)} Hz ({ts:.0f}+{tm:.0f}s)", flush=True)
    d_got, f_got = rows[-1]["tip_deflection_m"], rows[-1]["freqs_hz"][0]
    pd, d_ext = common.richardson([r["h"] for r in rows], [r["tip_deflection_m"] for r in rows])
    pf, f_ext = common.richardson([r["h"] for r in rows], [r["freqs_hz"][0] for r in rows])
    out = {"anchor": "Cantilever static + modal (CalculiX C3D10)", "bar_pct": 1.0,
           "source": "Euler-Bernoulli and Timoshenko beam theory; Cowper (1966) shear coefficient; Blevins (1979) Table 8-1",
           "targets": {"deflection_EB_m": D_EB, "deflection_Timoshenko_m": D_TIM, "f1_EB_hz": F_EB, "f1_Timoshenko_hz": f_tim},
           "rows": rows,
           "deflection": dict(got=d_got, extrapolated=d_ext, observed_order=pd,
                              err_vs_timoshenko_pct=(d_got - D_TIM) / D_TIM * 100,
                              err_vs_eb_pct=(d_got - D_EB) / D_EB * 100),
           "f1": dict(got=f_got, extrapolated=f_ext, observed_order=pf,
                      err_vs_timoshenko_pct=(f_got - f_tim) / f_tim * 100,
                      err_vs_eb_pct=(f_got - F_EB) / F_EB * 100)}
    for k in ("deflection", "f1"):
        out[k]["verdict"] = "PASS" if abs(out[k]["err_vs_timoshenko_pct"]) < out["bar_pct"] else "FAIL"
    print(f"targets: tip EB {D_EB * 1e3:.5f} mm, Timoshenko {D_TIM * 1e3:.5f} mm; f1 EB {F_EB:.4f} Hz, Timoshenko {f_tim:.4f} Hz")
    common.save("cantilever_ccx", out)


if __name__ == "__main__":
    main()
