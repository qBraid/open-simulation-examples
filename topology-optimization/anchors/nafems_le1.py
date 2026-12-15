"""NAFEMS LE1: elliptic membrane, plane stress. Target sigma_yy(D) = 92.7 MPa.

Source: NAFEMS, "The Standard NAFEMS Benchmarks", rev. 3 (1990), test LE1;
reproduced in the Abaqus Benchmarks Manual, sec. 4.2.1 "LE1: Plane stress elements -
elliptic membrane".
Quarter model: inner ellipse (x/2)^2 + y^2 = 1, outer ellipse (x/3.25)^2 + (y/2.75)^2 = 1,
thickness 0.1 m, E = 210 GPa, nu = 0.3, uniform outward normal pressure 10 MPa on the
outer edge; symmetry ux = 0 on x = 0, uy = 0 on y = 0. Point D = (2, 0).
Units: m and MPa (stress is independent of the length unit here).

Two discretisations on the same gmsh geometry, refined globally:
  * FEniCSx: P2 triangles on a curved (second-order) mesh, sigma_yy L2-projected to P2
  * CalculiX: CPS8 serendipity quads (Abaqus element name), nodal-averaged stress
Usage: python nafems_le1.py   (writes results/anchors/nafems_le1.json)
"""
import time

import gmsh
import numpy as np

import common

E, NU, T, P = 210e3, 0.3, 0.1, 10.0
TARGET = 92.7
D = np.array([2.0, 0.0, 0.0])
H = [0.2, 0.1, 0.05, 0.025]


def geometry(h, quads):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("le1")
    occ = gmsh.model.occ
    outer = occ.addDisk(0, 0, 0, 3.25, 2.75)
    inner = occ.addDisk(0, 0, 0, 2.0, 1.0)
    box = occ.addRectangle(0, 0, 0, 4, 4)
    ring, _ = occ.cut([(2, outer)], [(2, inner)])
    q, _ = occ.intersect(ring, [(2, box)])
    occ.synchronize()
    surf = q[0][1]
    curves = {"x0": [], "y0": [], "outer": [], "inner": []}
    for _, c in gmsh.model.getBoundary([(2, surf)], oriented=False):
        x, y, _ = occ.getCenterOfMass(1, c)
        if abs(x) < 1e-9:
            curves["x0"].append(c)
        elif abs(y) < 1e-9:
            curves["y0"].append(c)
        elif (x / 3.25) ** 2 + (y / 2.75) ** 2 > 0.8:
            curves["outer"].append(c)
        else:
            curves["inner"].append(c)
    gmsh.model.addPhysicalGroup(2, [surf], 1)
    for tag, key in ((1, "x0"), (2, "y0"), (3, "outer"), (4, "inner")):
        gmsh.model.addPhysicalGroup(1, curves[key], tag)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    if quads:
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 8)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)


def solve_fenicsx(h):
    from mpi4py import MPI
    import ufl
    from dolfinx import fem, geometry as dgeo
    from dolfinx.fem.petsc import LinearProblem
    from dolfinx.io import gmsh as dgmsh

    geometry(h, quads=False)
    md = dgmsh.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
    gmsh.finalize()
    msh, ft = md.mesh, md.facet_tags
    V = fem.functionspace(msh, ("Lagrange", 2, (2,)))
    mu = E / (2 * (1 + NU))
    lam = E * NU / ((1 + NU) * (1 - 2 * NU))
    lam_ps = 2 * lam * mu / (lam + 2 * mu)  # plane stress

    def sigma(u):
        eps = ufl.sym(ufl.grad(u))
        return 2 * mu * eps + lam_ps * ufl.tr(eps) * ufl.Identity(2)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    n = ufl.FacetNormal(msh)
    a = ufl.inner(sigma(u), ufl.sym(ufl.grad(v))) * ufl.dx
    L = ufl.dot(P * n, v) * ds(3)
    fdim = 1
    bcs = [fem.dirichletbc(0.0, fem.locate_dofs_topological(V.sub(0), fdim, ft.find(1)), V.sub(0)),
           fem.dirichletbc(0.0, fem.locate_dofs_topological(V.sub(1), fdim, ft.find(2)), V.sub(1))]
    opts = {"ksp_type": "preonly", "pc_type": "lu"}
    uh = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="le1u_", petsc_options=opts).solve()
    uh = uh[0] if isinstance(uh, tuple) else uh
    W = fem.functionspace(msh, ("Lagrange", 2))
    s, w = ufl.TrialFunction(W), ufl.TestFunction(W)
    syy = LinearProblem(s * w * ufl.dx, sigma(uh)[1, 1] * w * ufl.dx,
                        petsc_options_prefix="le1s_", petsc_options=opts).solve()
    syy = syy[0] if isinstance(syy, tuple) else syy
    tree = dgeo.bb_tree(msh, msh.topology.dim)
    cells = dgeo.compute_colliding_cells(msh, dgeo.compute_collisions_points(tree, D[None, :]), D[None, :])
    val = float(syy.eval(D[None, :], np.array([cells.links(0)[0]], dtype=np.int32))[0])
    return val, V.dofmap.index_map.size_global * 2


def solve_ccx(h):
    geometry(h, quads=True)
    xyz, blocks = common.gmsh_volume_mesh(gmsh, 2)
    gmsh.finalize()
    x, y = xyz[:, 0], xyz[:, 1]
    tol = 1e-6
    on_outer = np.abs((x / 3.25) ** 2 + (y / 2.75) ** 2 - 1) < 1e-6
    faces = common.faces_on(blocks, on_outer)
    nd = int(np.argmin(np.linalg.norm(xyz - D, axis=1)))
    assert np.linalg.norm(xyz[nd] - D) < 1e-9
    wd = common.RUNS / f"le1_h{h}"
    wd.mkdir(parents=True, exist_ok=True)
    with open(wd / "mesh.inp", "w") as f:
        common.write_mesh_inp(f, xyz, blocks, two_d=True)
        common.write_nset(f, "NX0", np.where(np.abs(x) < tol)[0])
        common.write_nset(f, "NY0", np.where(np.abs(y) < tol)[0])
    load = "".join(f"{e}, P{lab}, {-P}\n" for e, lab in faces)  # negative pressure = outward traction
    deck = f"""*INCLUDE, INPUT=mesh.inp
*MATERIAL, NAME=STEEL
*ELASTIC
{E}, {NU}
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
{T}
*BOUNDARY
NX0, 1, 1
NY0, 2, 2
*STEP
*STATIC
*DLOAD
{load}*NODE FILE
U
*EL FILE
S
*END STEP
"""
    sec = common.run_ccx(wd, "le1", deck)
    s = common.read_frd(wd / "le1.frd", "STRESS")
    return s[nd + 1][1], 2 * len(xyz), len(faces), sec


def main():
    rows = []
    for h in H:
        t = time.time()
        fx, ndof_fx = solve_fenicsx(h)
        tf = time.time() - t
        cx, ndof_cx, nfaces, tc = solve_ccx(h)
        rows.append(dict(h=h, fenicsx_syy=fx, fenicsx_dofs=ndof_fx, fenicsx_s=round(tf, 1),
                         ccx_syy=cx, ccx_dofs=ndof_cx, ccx_loaded_faces=nfaces, ccx_s=round(tc, 1)))
        print(f"h={h}: FEniCSx P2 {fx:.3f} MPa ({ndof_fx} dofs)  CalculiX CPS8 {cx:.3f} MPa ({ndof_cx} dofs)", flush=True)
    out = {"anchor": "NAFEMS LE1 elliptic membrane", "quantity": "sigma_yy at D (2, 0), MPa",
           "target": TARGET, "bar_pct": 1.0,
           "source": "NAFEMS, The Standard NAFEMS Benchmarks, rev. 3 (1990), LE1; Abaqus Benchmarks Manual 4.2.1",
           "rows": rows}
    for key in ("fenicsx", "ccx"):
        got = rows[-1][f"{key}_syy"]
        p, ext = common.richardson([r["h"] for r in rows], [r[f"{key}_syy"] for r in rows])
        err = (got - TARGET) / TARGET * 100
        out[key] = dict(got=got, err_pct=err, observed_order=p, extrapolated=ext,
                        verdict="PASS" if abs(err) < out["bar_pct"] else "FAIL")
    common.save("nafems_le1", out)


if __name__ == "__main__":
    main()
