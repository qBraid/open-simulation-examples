---
name: fea-stack
description: Structural finite elements and topology optimization on qBraid with open-source tools (CalculiX, FEniCSx, gmsh, scikit-fem, CHOLMOD, SIMP top88/top3d ports), packaged as the qBraid environment `fea`. Use when a user asks for an Ansys Mechanical, Abaqus or OptiStruct alternative, wants stresses, deflections or natural frequencies of a part, has an Abaqus .inp deck to run, wants to size, verify or lightweight a part, reproduce a published topology-optimization benchmark, design a bracket or beam for given loads, or export a printable STL. Gives the solver decision rules, the NAFEMS and beam-theory known-answer checks to run first, verified numbers, traps and limits.
metadata:
  version: "0.4.0"
  status: "provisional"
  verified: "2026-12-15"
---

# FEA stack: verified structural analysis and topology optimization

Open-source linear-elastic FE (CalculiX, FEniCSx, scikit-fem) and SIMP topology
optimization. Every result is checked against NAFEMS benchmarks, beam theory and
the published reference codes before any design claim.

Start from the user's goal: if it is unclear whether they want the best
solution or the best quantum solution, ask (see solution-router).

## "I need an Ansys Mechanical / Abaqus alternative": the first answer

For linear static, modal and buckling work on a part, use **CalculiX** (`ccx`). It
reads Abaqus-style keyword decks (`*NODE`, `*ELEMENT, TYPE=C3D10`, `*STATIC`,
`*FREQUENCY`, `*BUCKLE`, `*DLOAD`, `*BOUNDARY`), so an existing Abaqus `.inp`
often runs with small edits. Use gmsh for geometry and meshing (it reads STEP and
IGES through OpenCASCADE). Use **FEniCSx** when the physics is not in a catalogue,
such as a custom weak form or coupled fields. On the same gmsh mesh, both
reproduce NAFEMS LE1 and LE10 and a beam's deflection and first frequency to
0.03-0.42 % (table below).

Be honest about what you are offering. It is a solver, not Workbench. You get no
CAD-integrated GUI, no certified solver, no vendor support, and no
element-library or material-model breadth to match Abaqus. CalculiX does have
nonlinear material, contact and buckling, but this skill hasn't verified them. Run
its known-answer checks first (below), then the user's model.

## Get the scripts

The worked example lives in `topology-optimization/` of
https://github.com/qBraid/open-simulation-examples:

```bash
git clone --depth 1 https://github.com/qBraid/open-simulation-examples
```

All script paths below are relative to that directory. Its README has the full
reproduce block and every result. The classic FE anchors are in `anchors/`.

## Environment (verified 2026-12-15)

Install the qBraid environment **`fea`** (`qbraid envs install fea_czrfmp`; publication requested 2026-12-16; if the install can't find it, it is still in review, so build from `topology-optimization/env/`). Then pick
the kernel "Python 3 [fea]", or run `<env>/pyenv/bin/python` from a terminal. It is
2.2 GB and contains:
- FEniCSx 0.11 (dolfinx, basix, ffcx, UFL; PETSc 3.25 with MUMPS, SLEPc 3.25, MPICH);
- CalculiX `ccx` 2.24 (ARPACK for `*FREQUENCY`);
- gmsh 4.15, meshio 5.3, pyvista 0.49 / VTK 9.7;
- scikit-fem 12.0, scikit-sparse 0.5 (CHOLMOD, SuiteSparse 7.10), numpy 2.5, scipy 1.18;
- scikit-image 0.26, trimesh 5.2, matplotlib 3.11.

`ccx`, `gmsh` and `mpiexec` are on PATH inside the env's Python, so
`subprocess.run(["ccx", "-i", job])` works from a notebook. From a plain shell,
call `<env>/pyenv/bin/ccx`.

Without qBraid, rebuild it from the pinned conda-forge lock file:
`micromamba create -p ./env --file env/fea-linux-64.lock.txt`. `env/` also holds the
packing scripts.

How it is built, so you can repair or extend it:
- **Python and native libraries.** The env is a venv on the Lab image's CPython 3.12.
  The conda-forge libraries sit in `pyenv/lib`, and binaries find them through
  relative RPATHs.
- **The start-up hook.** `zzz_fea.pth` runs `fea_runtime.setup()` at every start.
  It re-execs once with `pyenv/lib` first on `LD_LIBRARY_PATH`, because conda's
  OpenSSL 3.3 has to win over the host's 3.0, which the interpreter has already
  loaded. It then puts `pyenv/bin` on PATH, picks the host `gcc` for the FEniCSx JIT
  and sets `QT_PLUGIN_PATH`.
- **Trimmed packages.** The conda compiler toolchain, LLVM, headers and the conda
  Python are left out (about 1.3 GB). So the FEniCSx JIT needs the image's `gcc` and
  `/usr/include/python3.12`, which the Lab image has.
- **Tests passed.** It passed a clean-shell run (`env -i`), a run through the real
  Jupyter kernel, and the relocation test (copied to a new path and run there).
  It has not yet had a fresh `qbraid envs install` on another pod or account,
  which is the definitive check.

**Octave is not in the env.** It adds about 1 GB and is needed only to rerun the
MATLAB reference codes. For that, run
`micromamba create -p /tmp/oct -c conda-forge octave` and
`export OCTAVE_HOME=/tmp/oct`.

## What to reach for

| Need | Tool | Why |
|---|---|---|
| Static, modal or buckling analysis of a part; Abaqus `.inp` in hand | CalculiX `ccx` (verified here: C3D10, CPS8) | Abaqus keyword syntax, mature element library, `*FREQUENCY` via ARPACK; 124k dofs (LE10) in about 6 min on one shared core |
| Custom physics, weak forms, PETSc-scale or MPI | FEniCSx (dolfinx) | Weak forms in UFL, PETSc/MUMPS/SLEPc solvers |
| Geometry and meshing (STEP/IGES, curved second-order meshes, local refinement) | gmsh Python API | Feeds both solvers; see the node-order trap |
| Mesh conversion and output | meshio, pyvista | VTU/XDMF/INP; off-screen rendering |
| Compliance topology optimization, 2D | `topopt.top88` (port of Andreassen et al. 2011) | Matches the published code to round-off; seconds per run |
| Compliance topology optimization, 3D | `topopt.simp3d` / `topopt.top3d` (port of Liu & Tovar 2014) | Same H8 element, filter and OC update as the reference; adds passive regions, multiple load cases and Heaviside projection |
| Quick independent FE check, pure Python | scikit-fem with P2 tetrahedra | Higher order, converges fast |
| Linear solves in Python | CHOLMOD via scikit-sparse | 5 to 20 times faster than SuperLU for SPD stiffness matrices |
| Printable output | scikit-image marching cubes, then trimesh Taubin smoothing, then STL | Watertight mesh for slicing |

## Known answers (run these first)

All anchors use the `fea` env on a qBraid Lab pod with 1 core. Each is the finest of
4 globally refined gmsh meshes. Scripts are in `anchors/`; results are in
`results/anchors/*.json`.

| Anchor | Solver, element | Target (source) | Got | Error | Verdict |
|---|---|---|---|---|---|
| NAFEMS LE1 elliptic membrane, σyy at D | FEniCSx P2 tri, 82k dofs | 92.7 MPa (NAFEMS, *Standard NAFEMS Benchmarks*, 1990) | 92.52 (extrapolated 92.68) | −0.19 % | PASS, bar 1 % |
| same | CalculiX CPS8, 54k dofs | 92.7 MPa | 93.09 (extrapolated 93.00) | +0.42 % | PASS, bar 1 % |
| NAFEMS LE10 thick plate, σyy at D | FEniCSx P2 tet, 124k dofs | −5.38 MPa (NAFEMS 1990; Davies, Fenner, Lewis, *Background to Benchmarks*, 1993) | −5.369 | −0.20 % | PASS, bar 5 % |
| same | CalculiX C3D10, 124k dofs | −5.38 MPa | −5.382 | +0.03 % | PASS, bar 5 % |
| Cantilever L/h = 20, tip deflection | CalculiX C3D10, 67k dofs | 3.0535 mm, Timoshenko (Cowper 1966 κ); E–B 3.0476 | 3.0419 | −0.38 % | PASS, bar 1 % |
| Cantilever, 1st bending frequency | CalculiX C3D10, `*FREQUENCY` | 41.694 Hz, Timoshenko beam; E–B 41.776 (Blevins 1979) | 41.799 | +0.25 % | PASS, bar 1 % |

Notes:
- **LE10 bar.** Published commercial fine-mesh results scatter 3 to 7 % above 5.38 in
  magnitude (Abaqus C3D20 −5.64, C3D10 −5.77; COMSOL −5.72; OptiStruct Hex20 5.58),
  hence the 5 % bar. With a 3× finer zone around D, both open solvers converge to
  about −5.37 to −5.38.
- **Cantilever.** The 3D clamp restrains the root section, which beam theory ignores,
  so the 3D answers sit 0.3 to 0.4 % stiffer than Timoshenko. That is physics, not error.

## Decision rules

- **Element choice for a stress or deflection verdict.** Use quadratic elements
  (C3D10, C3D20R, CPS8, or P2 in FEniCSx) on a curved, second-order gmsh mesh
  (`gmsh.model.mesh.setOrder(2)`). Refine locally where you read stress. Quote the
  value from the finest of at least 3 meshes, with its Richardson trend.
- **Stress at a point.** CalculiX `.frd` stresses are extrapolated to the nodes and
  averaged. In FEniCSx, L2-project the stress component to P2 and evaluate it. Both
  converge, from different sides on LE1 (CalculiX +0.4 %, FEniCSx −0.2 %).
- **Brick resolution in topology optimization.** Use at least 6 to 10 trilinear bricks
  across a member. The H8 brick shear-locks in bending: a cantilever with 8 bricks
  through the depth is 1.0 % too stiff against the 3D continuum, and 3.6 % with 4.
  Use quadratic elements, as above, when you need a stress or deflection verdict,
  not a layout.
- **Filter radius.** Use 0.04 × domain width for 2D benchmarks (the top88 convention),
  and 1.5 to 2 bricks in 3D. Too small gives checkerboards and members thinner than
  the mesh can represent.
- **Crisp designs.** Use a density filter plus Heaviside projection with continuation
  (β 1 → 16). The grey fraction should be under about 2 % before you export an STL.
- **Stress in an optimized design.** Report the 99th percentile of element von Mises
  stress, excluding elements next to clamps and loaded holes (boundary-condition
  singularities). Quote it against yield as a linear-elastic safety factor, and say so.
- **Stopping rule.** top3d's default (`change < 0.01`) may never trigger, and whether
  it does depends on round-off (see the traps). Compare to a reference at matched
  iteration counts.
- **CPU, not GPU.** These problems are bound by the sparse direct solve:
  - up to about 200k unknowns a factorization takes seconds on 2 threads;
  - the 2 mm bracket (160 design iterations) took 21 min on 1 thread;
  - the 1.5 mm version is an estimated 1 to 2 hours on a `cpu-8v-32g` instance.
- **Bigger runs.** For a finer bracket or a sweep, launch a CPU instance (`cpu-8v-32g` or
  `cpu-32v-128g` from `qbraid compute list`) with the qbraid-cloud-orchestration skill.
  Set `--max-session`, and terminate it when done.

## Mandatory verification (do these before claiming a result)

1. **Solver check (any stress or frequency claim).** Run the anchor matching the
   analysis on the same code path: `anchors/nafems_le1.py` (2D), `anchors/nafems_le10.py`
   (3D solid), `anchors/cantilever_ccx.py` (beam statics and modes). Each must PASS
   as in the table above.
2. **Element check (topology optimization).** The H8 stiffness matrix must match
   top3d's closed-form `lk_H8` (achieved: max difference 1.7e-16).
3. **Analytic check.** A clamped cantilever (L/h = 10, ν = 0.3) has Timoshenko tip
   deflection 4030.6/E for a unit load. The 3D continuum answer is 0.69 % below, and
   H8 and P2 must converge to it (achieved: within 0.14 %). Script: `validate_fe.py`.
4. **Benchmark check.**
   - Cases: top88 (MBB 60 × 20 / 150 × 50 / 300 × 100, volume fraction 0.5, p = 3,
     filter radius 0.04 × width; sensitivity and density filters) and top3d
     (60 × 20 × 4, 0.3, 3, 1.5), against the published codes run in Octave.
   - Bar: final compliance within 1 %.
   - Achieved: the ports match to about 1e-8 for 50 or more iterations, and top3d at
     200 iterations differs by 0.003 %.
   - In a new environment, run `reverify_env.py --skip-slow`. It reruns the ports
     against the stored reference histories.
   - In the `fea` env (2026-12-15): all 9 cases PASS. top88 matches to 1e-4 % or better. top3d is +0.0025 % at 200 iterations. The 46-min `300x100_ft2` was not rerun. The published codes, refetched and rerun in Octave 10.3, reproduce the stored top88 histories exactly. The top3d reference lands 0.18 % from its earlier run (chaotic OC tail), and the port is within 0.19 % of it.

## Traps (all hit for real)

- **CalculiX 2D faces are edges P1..P4.** For CPS/CPE/CAX elements, `*DLOAD` face `P1`
  is edge 1-2, `P2` is edge 2-3, and so on, as in Abaqus. Using the 3D-brick labels
  (`P3`..`P6` for the edges) is accepted without a warning: it loads the wrong
  edges. On LE1 this flipped σyy to −92 MPa, and it got worse under refinement.
- **gmsh → Abaqus node order.** Tet10 differs: gmsh swaps the last two mid-edge nodes
  (indices 8 and 9). Tri6 and quad8 match. Hex20 differs more; use meshio's
  permutation. A wrong order still runs and gives wrong stresses. Check with a
  known answer.
- **Venv start-up hook ran twice per process.** Ubuntu's patched `site.py` processes
  a venv's site-packages twice, so a `.pth` hook that re-execs needs a once-per-process
  flag. Without it, `python -c pass` hung in an endless `execv` loop.
- **conda console scripts keep the build prefix.** They use pip's long shebang form
  (`#!/bin/sh` then `'''exec' "<prefix>/bin/python3.12"`), which a first-line `sed`
  misses. The env rewrites every script to a self-locating trampoline
  (`env/relocate_fixups.py`).
- **scikit-sparse 0.5 changed its API.** `cholesky(A)` is no longer callable as a solver.
  Use `cho_factor(A).solve(b)`. `topopt.solve_spd` handles both versions.
- **top3d's early stop depends on round-off.**
  - The stored port stopped at iteration 135 on `change < 0.01`.
  - In the `fea` env the same code ran to the 200-iteration cap, like the reference.
    The compliance is within 0.003 % either way.
- **conda-forge Octave 10.3 doesn't know its own install prefix.** It fails with
  `'mkdir' undefined` or `'repmat' undefined`. Fix it with `export OCTAVE_HOME=<prefix>`.
- **Don't redistribute top88.m or top3d.m.** Their authors reserve the rights. Fetch
  them at run time (`reference/fetch_reference.sh`), and make headless copies that
  only remove plotting and save the design.
- **Never edit a shell script while bash is running it.** bash reads scripts
  incrementally, so the edit corrupts the run. Write a new script instead.

## Show it

`topology-optimization/viewer.html` is the pattern: marching cubes on
interpolated density snapshots in the browser, plus the Python-smoothed final
mesh, von Mises heat map and load glyphs. Build it with
`export_viewer_data.py` and `build_viewer.py`, and render it with the
agent-canvas skill. For FE results, pyvista can write VTU or off-screen PNGs;
CalculiX `.frd` files are plain text (`anchors/common.py` has a reader).
Benchmark discipline (criteria before results, honest negatives) follows
**qbraid-quantum-scientist**.

## Limits to state every time

- **Verified scope.** Linear elastic, small strain: statics, the first bending mode,
  and a compliance objective.
- **Not verified here.** Contact, plasticity, large deformation, buckling and fatigue.
  CalculiX has keywords for several of these; run a published known answer before
  relying on one.
- **Topology optimization.** No overhang, minimum-member-size or stress constraints.
- **What commercial tools add.**
  - Abaqus/ATOM, Ansys and OptiStruct add those constraints, a CAD-integrated workflow,
    certified solvers and support.
  - The optimization core (SIMP, filters, projection, multiple load cases) is the same
    algorithm family.

## Quantum: the short answer

**No credible near-term path.** The FE solve is a large sparse linear system;
quantum linear-system algorithms need fault-tolerant hardware and lose their
speedup to loading the stiffness data and reading out the displacement field.
Topology optimization written as a QUBO has been shown only at toy size, far
below what a SIMP run solves in seconds. Give the validated classical answer;
any QPU run is priced with `qbraid devices get` and confirmed with the user
first. For the full answer and the experiment protocol, use the
**quantum-readiness** skill (section "Differential equations and simulation";
for the QUBO angle, section "Optimization").

## Verification stamp

- 2026-12-15, `fea` env: Python 3.12.3 (host), numpy 2.5.5, scipy 1.18.1,
  scikit-sparse 0.5.1, dolfinx 0.11.0, PETSc 3.25.6, CalculiX 2.24, gmsh 4.15.2.
  - Tests: anchors, port re-verification, clean-shell, kernel and relocation tests.
  - Machine: the qBraid subscription pod, 1 core per job, shared with other work.
  - Wall time: LE1 under 2 min; LE10 about 15 min; cantilever 4 min; port re-verification about 34 min.
  - Octave 10.3.0 in a throwaway `/tmp` prefix: top88 MBB 60 × 20 and the cantilever (both filters) and top3d rerun on the pod in 28 min.
  - Cost: 0 credits.
- 2026-10-01: Octave 10.3 for the full reference set, run on a `gpu-l4` instance's CPU
  (1 thread). Ports: bracket 21 min; top88 suite 1 h; top3d 1.2-3.9 min.
