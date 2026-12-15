# Topology optimization: benchmarked, then built

Open-source SIMP topology optimization, verified against the published reference
codes and then used to design a printable titanium bracket for three load cases.
The viewer is `viewer.html`: a single self-contained page. It needs network access only
for the three.js CDN.

![bracket](results/viewer_bracket_light.png)

## What "top 10 %" means here, and the verdict

For design methods, the field measures itself against the published reference
implementations. The bar for this example:

| Bar | Source | Metric | Verdict |
|---|---|---|---|
| Reproduce **top88** (2D) | Andreassen, Clausen, Schevenels, Lazarov, Sigmund, *Struct Multidisc Optim* 43 (2011). MBB beam at the paper's three meshes, sensitivity and density filters; plus Sigmund's (2001) cantilever | Optimal compliance within 1 %, same layout | **Reached** (see table) |
| Reproduce **top3d** (3D) | Liu & Tovar, *Struct Multidisc Optim* 50 (2014), default cantilever 60 × 20 × 4 | Optimal compliance within 1 %, same layout | **Reached on compliance** (0.0032 % at matched iterations). Same topology; 4.6 % of the elements sit in a different place after iteration 56, see below |
| FE kernel correct | Timoshenko beam theory plus an independent P2 tetrahedral solution | Two discretisations agree on the 3D continuum answer | **Reached**: within 0.14 % |
| Classic FE anchors | NAFEMS LE1 (σyy = 92.7 MPa), LE10 (σyy = −5.38 MPa); cantilever deflection and first frequency vs Timoshenko | Both open solvers (CalculiX, FEniCSx) within the bar on converged gmsh meshes | **Reached**: all within 0.42 % (bars 1 %, 5 % for LE10). See [anchors](#classic-fe-anchors-nafems-le1-le10-cantilever-static--modal) |
| Industrial-flavour 3D design | Titanium mounting bracket, 3 load cases, printable STL | Crisp design (< 1 % grey), stress below yield with margin, watertight STL | **Reached** at 2 mm resolution: 88 g, 0.03 % grey, linear-elastic safety factor 4.0, watertight STL. See [bracket](#the-titanium-bracket) |

The papers print designs, not compliance values. So the numerical reference is the
authors' own code, downloaded at run time and run **unmodified** in Octave 10.3. The
only edits are removing the plotting and saving the final design
(`reference/make_headless.py`).

## Results

### 2D: top88 (Python port vs the published code)

| case | compliance, Python | compliance, published code | Δ | max abs layout difference | iterations | identical until it. |
|---|---|---|---|---|---|---|
| top88_mbb_60x20_ft1 | 216.8137 | 216.8137 | -1.7e-05 % | 5.4e-11 | 106 / 106 | 106 |
| top88_mbb_150x50_ft1 | 219.5199 | 219.5199 | -9.7e-06 % | 1.1e-10 | 95 / 95 | 95 |
| top88_mbb_300x100_ft1 | 246.0584 | 246.0584 | -1.4e-05 % | 8.6e-11 | 61 / 61 | 61 |
| top88_mbb_60x20_ft2 | 233.7146 | 233.7146 | -1.2e-05 % | 1.0e-10 | 144 / 144 | 144 |
| top88_mbb_150x50_ft2 | 235.7337 | 235.7337 | -2.0e-05 % | 1.9e-10 | 362 / 362 | 362 |
| top88_mbb_300x100_ft2 | 260.8374 | stopped by cap at it. 467 | -1.8e-05 % at it. 467 | – | 1236 / ≥467 | 467 |
| top88_cant_32x20_ft1 | 57.2805 | 57.2805 | +3.6e-05 % | 5.0e-11 | 72 / 72 | 72 |
| top88_cant_32x20_ft2 | 60.4441 | 60.4441 | +6.9e-05 % | 4.9e-11 | 94 / 94 | 94 |

The iterates are identical to round-off for long stretches; `identical_until_iter` in
`results/benchmarks.json` gives the first iteration where they differ by more than 1e-6.
Late in a run, the optimality-criteria update can oscillate. There, round-off differences
between two sparse solvers (CHOLMOD and Octave's solver) are amplified, and each run can
stop at a slightly different iteration. The final compliances still agree to well inside
the 1 % bar.

### 3D: top3d

| case | compliance, Python | compliance, published code | Δ | max abs layout difference | iterations | identical until it. |
|---|---|---|---|---|---|---|
| top3d_60x20x4 | 2418.1163 | 2416.6404 | +6.1e-02 % | 4.9e-01 | 135 / 200 | 56 |
| top3d_60x20x4_200it | 2416.7189 | 2416.6404 | +3.2e-03 % | 4.7e-01 | 200 / 200 | 56 |

`top3d_60x20x4` stops on the code's own rule (`change < 0.01`). The reference never meets that rule, because the OC update oscillates around 0.016, so it stops at its 200-iteration cap. `top3d_60x20x4_200it` forces the port to the same 200 iterations for a like-for-like comparison.

### FE validation: clamped cantilever, L/h = 10

| quantity | value |
|---|---|
| Euler–Bernoulli | 4000.0 |
| Timoshenko (Cowper κ = 0.8497) | 4030.6 |
| 3D continuum (P2 tetrahedra, extrapolated, order 1.93) | 4003.0 (-0.69 % vs Timoshenko) |
| H8 Richardson (order 1.76) | 4008.6 (+0.14 % vs continuum) |

| H8 bricks through depth | unknowns | tip deflection | error vs 3D continuum |
|---|---|---|---|
| 1 | 132 | 2591.2 | -35.27 % |
| 2 | 567 | 3503.2 | -12.49 % |
| 4 | 3,075 | 3859.4 | -3.59 % |
| 8 | 19,683 | 3964.6 | -0.96 % |

The 3D continuum answer sits 0.69 % below Timoshenko, because a fully clamped 3D root
restrains the cross-section, which beam theory ignores. The trilinear brick (the element
used by top3d and by the bracket) is stiff in bending. That is why the bracket keeps at
least 6 to 10 bricks across its members.

### Classic FE anchors (NAFEMS LE1, LE10, cantilever static + modal)

Before trusting any stress or frequency from the open stack, it must reproduce the
textbook answers a Mechanical or Abaqus user checks first. Both solvers in the `fea`
environment (FEniCSx 0.11 and CalculiX 2.24) on gmsh meshes, globally refined, 1 core.
Scripts: `anchors/nafems_le1.py`, `anchors/nafems_le10.py`, `anchors/cantilever_ccx.py`;
results in `results/anchors/`.

| anchor | solver, element | finest mesh | target | got | error | Richardson extrapolation | verdict (bar) | source |
|---|---|---|---|---|---|---|---|---|
| LE1 elliptic membrane, σyy at D (MPa) | FEniCSx P2 triangles | h = 0.025 m, 82,134 dofs | 92.7 | 92.524 | -0.19 % | 92.677 (order 1.84) | **PASS** (< 1 %) | NAFEMS, The Standard NAFEMS Benchmarks, rev. 3 (1990), LE1 |
| LE1 elliptic membrane, σyy at D (MPa) | CalculiX CPS8 | h = 0.025 m, 54,386 dofs | 92.7 | 93.085 | +0.42 % | 93.004 (order 1.18) | **PASS** (< 1 %) | NAFEMS, The Standard NAFEMS Benchmarks, rev. 3 (1990), LE1 |
| LE10 thick plate, σyy at D (MPa) | FEniCSx P2 tetrahedra | h = 0.1 m, 123,543 dofs | -5.38 | -5.369 | -0.20 % | -5.373 (order 3.64) | **PASS** (< 5 %) | NAFEMS, The Standard NAFEMS Benchmarks, rev. 3 (1990), LE10 |
| LE10 thick plate, σyy at D (MPa) | CalculiX C3D10 | h = 0.1 m, 123,543 dofs | -5.38 | -5.382 | +0.03 % | -5.380 (order 4.40) | **PASS** (< 5 %) | NAFEMS, The Standard NAFEMS Benchmarks, rev. 3 (1990), LE10 |
| Cantilever L/h = 20, tip deflection (mm) | CalculiX C3D10 | h = 0.01 m, 66,750 dofs | 3.0534 Timoshenko (3.0476 Euler–Bernoulli) | 3.0419 | -0.38 % (-0.19 % vs E–B) | 3.0425 (order 2.69) | **PASS** (< 1 %) | beam theory: Cowper (1966) κ, Blevins (1979) Table 8-1 |
| Cantilever L/h = 20, 1st bending frequency (Hz) | CalculiX C3D10 | h = 0.01 m, 66,750 dofs | 41.6940 Timoshenko (41.7758 Euler–Bernoulli) | 41.7987 | +0.25 % (+0.05 % vs E–B) | 41.7928 (order 2.42) | **PASS** (< 1 %) | beam theory: Cowper (1966) κ, Blevins (1979) Table 8-1 |

NAFEMS LE1 elliptic membrane, mesh convergence (σyy at D, MPa):

| h (m) | FEniCSx | dofs | CalculiX | dofs |
|---|---|---|---|---|
| 0.2 | 90.193 | 1,608 | 95.312 | 1,134 |
| 0.1 | 90.712 | 5,666 | 93.424 | 3,868 |
| 0.05 | 92.128 | 21,122 | 93.189 | 14,380 |
| 0.025 | 92.524 | 82,134 | 93.085 | 54,386 |

NAFEMS LE10 thick plate, mesh convergence (σyy at D, MPa):

| h (m) | FEniCSx | dofs | CalculiX | dofs |
|---|---|---|---|---|
| 0.3 | -5.366 | 8,580 | -5.435 | 8,580 |
| 0.2 | -5.393 | 19,212 | -5.414 | 19,212 |
| 0.14 | -5.360 | 50,565 | -5.387 | 50,565 |
| 0.1 | -5.369 | 123,543 | -5.382 | 123,543 |

Cantilever, mesh convergence (CalculiX C3D10):

| h (m) | dofs | tip deflection (mm) | f1 (Hz) |
|---|---|---|---|
| 0.025 | 5,661 | 3.03933 | 41.8222 |
| 0.0167 | 20,376 | 3.04045 | 41.8116 |
| 0.0125 | 39,669 | 3.04146 | 41.8030 |
| 0.01 | 66,750 | 3.04192 | 41.7987 |

How to read these:

- **LE1.** The two solvers converge from opposite sides. FEniCSx uses an L2-projected
  P2 stress; CalculiX extrapolates to the nodes and averages. Both are inside 0.5 %.
- **LE10.** Published commercial fine-mesh results scatter 3 to 7 % above 5.38 in
  magnitude, on the coarse NAFEMS meshes:
  - Abaqus Benchmarks Manual 4.2.10: C3D20 −5.64, C3D20R −5.53, C3D10 −5.77 MPa;
  - COMSOL thick_plate model: −5.72;
  - Altair OptiStruct OS-V 0060: Hex20 5.58.

  Hence the 5 % bar. Here, with a 3× finer zone around D, both open solvers settle at
  −5.37 to −5.38. The FEniCSx sequence is not monotone, so its Richardson order is
  only indicative.
- **Cantilever.** The 3D clamp restrains the root section (no warping or Poisson
  contraction), which beam theory ignores. The 3D answers are therefore 0.3 to 0.4 %
  stiffer than Timoshenko in both deflection and frequency, consistent with
  `validate_fe.py` at L/h = 10. The Timoshenko frequency is a converged 1D
  shear-and-rotary-inertia beam solve inside the script.

### The titanium bracket

Design space 96 × 48 × 36 mm, 2.0 mm bricks (20,736 elements, 69,825 unknowns), Ti-6Al-4V, 12 % of the volume, three load cases on the pin minimised together, Heaviside projection to β = 16.

| quantity | value |
|---|---|
| mass | 88.2 g (solid block 734.9 g) |
| design iterations / wall time | 160 / 21.4 min |
| grey (0.1 < ρ < 0.9) elements | 0.03 % |
| von Mises p99 in the body | 219.3 MPa (max 237.9 MPa) |
| linear-elastic safety factor vs 880 MPa yield (p99) | 4.01 |
| compliance LC1 vertical 8.0 kN | 3824.1 N·mm |
| compliance LC2 axial 6.0 kN | 376.9 N·mm |
| compliance LC3 45 deg 8.5 kN | 2467.4 N·mm |
| max displacement LC1 vertical 8.0 kN | 0.5633 mm |
| max displacement LC2 axial 6.0 kN | 0.0715 mm |
| max displacement LC3 45 deg 8.5 kN | 0.4338 mm |
| printable STL | `results/bracket_2mm.stl`: 27,696 triangles, watertight: True, mesh mass 88.2 g |

How it was made, and what is still open:

- **The run stopped at its 160-iteration cap, not on a convergence rule.** After the final projection step (β = 16) the OC update oscillates at its move limit, while the summed compliance stays within ±0.03 % (1517.2 to 1517.8). The design is settled; the stop rule is not met.
- **Resolution: 2 mm, not the planned 1.5 mm.** The 1.5 mm run (64 × 32 × 24, 161k unknowns) waited 35 minutes for a slot on the shared instance and was cancelled. On a dedicated `cpu-8v-32g` it is an estimated 1 to 2 hours. Finer bricks give thinner members and a smoother part; the layout should not change.
- **STL.** The density field is upsampled 2× (trilinear), contoured with marching cubes, and lightly Taubin-smoothed. The contour level (0.44) is chosen so the mesh carries exactly the optimized material volume (88.2 g), rather than using the nominal 0.5, which loses about 6 % on thin members.

## Reproduce

On qBraid, install the `fea` environment (`qbraid envs install fea_czrfmp`; private until published) and pick the kernel
"Python 3 [fea]", or run `~/.qbraid/environments/fea_<id>/pyenv/bin/python` from a terminal.
Elsewhere, rebuild it from the pinned conda-forge lock file `env/fea-linux-64.lock.txt`
(`micromamba create -p ./env --file env/fea-linux-64.lock.txt`). `env/` also holds the scripts
that turn that prefix into a relocatable qBraid environment (`pack_into_qbraid_env.sh`,
`relocate_fixups.py`, and the `fea_runtime.py` start-up hook). Octave is not in the
environment; it is only needed to rerun the reference codes:

```bash
# Octave for the reference codes only (conda-forge, ~1 GB)
micromamba create -p /tmp/oct -c conda-forge octave && export OCTAVE_HOME=/tmp/oct PATH=/tmp/oct/bin:$PATH

reference/fetch_reference.sh            # downloads top88.m / top3d.m and makes headless copies
(cd reference && octave-cli --no-gui run_reference.m cantilever)   # also: top3d, mbb, lk
python run_benchmarks.py all            # Python ports (single thread is fine)
python compare.py                       # results/benchmarks.json
python validate_fe.py                   # results/validation.json
BRACKET_H_MM=2.0 BRACKET_TAG=_2mm python bracket.py   # or 1.5 mm (default) on a bigger box
python export_viewer_data.py && python build_viewer.py # viewer.html
python reverify_env.py --skip-slow      # re-check the ports in a new environment (results/env_reverify.json)
(cd anchors && python nafems_le1.py && python nafems_le10.py && python cantilever_ccx.py)
python make_readme.py
```

**Re-verified in the `fea` qBraid environment** (2026-12-15; numpy 2.5.5, scipy 1.18.1, scikit-sparse 0.5.1), against the stored reference runs:

| case | port in the new env | stored reference | error | worst per-iteration difference | iterations | verdict (< 1 %) |
|---|---|---|---|---|---|---|
| top88_mbb_60x20_ft1 | 216.8137 | 216.8137 | -1.7e-05 % | 2.2e-05 % | 106 / 106 | **PASS** |
| top88_mbb_150x50_ft1 | 219.5199 | 219.5199 | -9.7e-06 % | 2.3e-05 % | 95 / 95 | **PASS** |
| top88_mbb_300x100_ft1 | 246.0584 | 246.0584 | -1.4e-05 % | 1.9e-05 % | 61 / 61 | **PASS** |
| top88_mbb_60x20_ft2 | 233.7146 | 233.7146 | -1.2e-05 % | 2.1e-05 % | 144 / 144 | **PASS** |
| top88_mbb_150x50_ft2 | 235.7337 | 235.7337 | -2.0e-05 % | 2.1e-05 % | 362 / 362 | **PASS** |
| top88_cant_32x20_ft1 | 57.2805 | 57.2805 | +3.6e-05 % | 8.3e-05 % | 72 / 72 | **PASS** |
| top88_cant_32x20_ft2 | 60.4441 | 60.4441 | +6.9e-05 % | 8.2e-05 % | 94 / 94 | **PASS** |
| top3d_60x20x4 | 2416.7001 | 2416.6404 | +2.5e-03 % | 2.0e-01 % | 200 / 200 | **PASS** |
| top3d_60x20x4_200it | 2416.7001 | 2416.6404 | +2.5e-03 % | 2.0e-01 % | 200 / 200 | **PASS** |

`top88_mbb_300x100_ft2` was not rerun (46 min; its reference stopped at the compute cap). In this environment `top3d_60x20x4` no longer stops at iteration 135 on `change < 0.01`: it runs to the 200-iteration cap like the reference. That early stop was round-off luck; the compliance agrees either way.

**Reference codes rerun** (GNU Octave 10.3.0 (conda-forge), 2026-12-15; published codes refetched and rerun unmodified (plotting removed)):

| case | fresh reference | stored reference | worst per-iteration difference | port vs fresh | layout max diff | verdict (< 1 %) |
|---|---|---|---|---|---|---|
| top88_cant_32x20_ft1 | 57.2805 (72 it.) | 57.2805 (72 it.) | 0.0e+00 % | +3.6e-05 % | 5.0e-11 | **PASS** |
| top88_cant_32x20_ft2 | 60.4441 (94 it.) | 60.4441 (94 it.) | 0.0e+00 % | +6.9e-05 % | 5.1e-11 | **PASS** |
| top88_mbb_60x20_ft1 | 216.8137 (106 it.) | 216.8137 (106 it.) | 0.0e+00 % | -1.7e-05 % | 6.2e-11 | **PASS** |
| top88_mbb_60x20_ft2 | 233.7146 (144 it.) | 233.7146 (144 it.) | 0.0e+00 % | -1.2e-05 % | 9.2e-11 | **PASS** |
| top3d_60x20x4_200it | 2412.1971 (200 it.) | 2416.6404 (200 it.) | 3.6e-01 % | +1.9e-01 % | 5.6e-01 | **PASS** |

The top88 reference runs reproduce bit for bit. The top3d reference does not reproduce exactly from run to run: after iteration 56 the OC update oscillates and amplifies round-off. Rerun, it lands 0.18 % from its earlier run, and the port stays within 0.19 % of both.

**Verification stamp.** date: 2026-10-01; env: conda-forge python 3.12, numpy 2.5, scipy 1.18, scikit-sparse 0.5 (CHOLMOD), scikit-fem 12.0, Octave 10.3 for the reference codes; machine: qBraid subscription pod (1 thread, nice) for Python runs and the 2 mm bracket; shared qBraid gpu-l4 instance (1 thread) for the Octave reference runs; wall: bracket 21 min, top88 suite 1 h (300x100 density filter alone 52 min), top3d 1.2-3.9 min, references about 50 min; cost: $0 on the pod; about 1 CPU-hour on the shared instance

**Verification stamp (`fea` environment).** date: 2026-12-15; env: qBraid `fea` (host Python 3.12.3, numpy 2.5.5, scipy 1.18.1, scikit-sparse 0.5.1, dolfinx 0.11.0, CalculiX 2.24, gmsh 4.15.2), Octave 10.3.0 in a throwaway conda prefix for the reference reruns; machine: qBraid subscription pod, 1 core per job, shared with other work; wall: port re-verification 34 min, Octave reruns 28 min, anchors about 25 min; cost: 0 credits

## Honest limits

- **Physics.** Linear elastic, small strain, compliance objective. No contact at the
  pin or bolts, plasticity, fatigue, buckling or thermal loads.
- **Manufacturing.** No overhang, minimum-member-size or build-direction constraints. The
  STL is a starting geometry for an additive-manufacturing engineer, not a qualified part.
- **Stress.** Element-centroid von Mises stress on trilinear bricks. The p99 excludes the
  elements next to the clamped pads and the loaded hole, where the boundary conditions
  create singularities.
- **Against Abaqus/ATOM, Ansys and OptiStruct.** The optimization core is the same family
  (SIMP, filters, projection, multiple load cases, passive regions). What the commercial
  tools add is manufacturing and stress constraints, nonlinear and contact analysis,
  certified solvers and support. That gap is real; this example doesn't claim to close it.
