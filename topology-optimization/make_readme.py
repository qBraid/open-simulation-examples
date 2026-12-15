"""Fill README_template.md with tables generated from the result files -> README.md."""
import json
from pathlib import Path

R = Path(__file__).parent / "results"
b = json.loads((R / "benchmarks.json").read_text())
v = json.loads((R / "validation.json").read_text())
t = (Path(__file__).parent / "README_template.md").read_text()


def row2d(k, x):
    if x.get("status", "complete") != "complete":
        return (f"| {k} | {x['compliance_python']:.4f} | stopped by cap at it. {x['compared_iterations']} | "
                f"{x['rel_diff_pct']:+.1e} % at it. {x['compared_iterations']} | – | {x['iterations_python']} / ≥{x['iterations_reference']} | "
                f"{x['identical_until_iter']} |")
    return (f"| {k} | {x['compliance_python']:.4f} | {x['compliance_reference']:.4f} | {x['rel_diff_pct']:+.1e} % | "
            f"{x['layout_max_abs_diff']:.1e} | {x['iterations_python']} / {x['iterations_reference']} | {x['identical_until_iter']} |")


hdr = "| case | compliance, Python | compliance, published code | Δ | max abs layout difference | iterations | identical until it. |\n|---|---|---|---|---|---|---|\n"
t = t.replace("RESULTS_TOP88", hdr + "\n".join(row2d(k, x) for k, x in b.items() if k.startswith("top88")))
t = t.replace("RESULTS_TOP3D", hdr + "\n".join(row2d(k, x) for k, x in b.items() if k.startswith("top3d")) +
              "\n\n`top3d_60x20x4` stops on the code's own rule (`change < 0.01`). The reference never meets that rule,"
              " because the OC update oscillates around 0.016, so it stops at its 200-iteration cap. `top3d_60x20x4_200it`"
              " forces the port to the same 200 iterations for a like-for-like comparison.")
c = v["continuum_3d"]
val = ("| quantity | value |\n|---|---|\n"
       f"| Euler–Bernoulli | {v['analytic']['euler_bernoulli']:.1f} |\n| Timoshenko (Cowper κ = {v['analytic']['kappa']:.4f}) | {v['analytic']['timoshenko']:.1f} |\n"
       f"| 3D continuum (P2 tetrahedra, extrapolated, order {c['observed_order']:.2f}) | {c['deflection']:.1f} ({c['vs_timoshenko_pct']:+.2f} % vs Timoshenko) |\n"
       f"| H8 Richardson (order {v['h8_richardson']['observed_order']:.2f}) | {v['h8_richardson']['extrapolated']:.1f} ({v['h8_richardson']['err_vs_continuum_pct']:+.2f} % vs continuum) |\n\n"
       "| H8 bricks through depth | unknowns | tip deflection | error vs 3D continuum |\n|---|---|---|---|\n" +
       "\n".join(f"| {r['n']} | {r['ndof']:,} | {r['deflection']:.1f} | {r['err_vs_continuum_pct']:+.2f} % |" for r in v["h8"]))
t = t.replace("RESULTS_VALIDATION", val)
tag = "" if (R / "bracket.json").exists() else "_2mm"
s = json.loads((R / f"bracket{tag}.json").read_text())
st = json.loads((R / "stl.json").read_text()) if (R / "stl.json").exists() else {}
br = (f"Design space {' × '.join(f'{d:g}' for d in s['design_space_mm'])} mm, {s['brick_mm']} mm bricks ({s['elements']:,} elements, {s['dofs']:,} unknowns), "
      f"Ti-6Al-4V, {s['volfrac'] * 100:.0f} % of the volume, three load cases on the pin minimised together, Heaviside projection to β = 16.\n\n"
      "| quantity | value |\n|---|---|\n"
      f"| mass | {s['mass_g']} g (solid block {s['full_block_mass_g']} g) |\n"
      f"| design iterations / wall time | {s['iterations']} / {s['seconds'] / 60:.1f} min |\n"
      f"| grey (0.1 < ρ < 0.9) elements | {s['grey_fraction'] * 100:.2f} % |\n"
      f"| von Mises p99 in the body | {s['vm_p99_MPa']} MPa (max {s['vm_max_body_MPa']} MPa) |\n"
      f"| linear-elastic safety factor vs 880 MPa yield (p99) | {s['safety_factor_p99']} |\n" +
      "".join(f"| compliance {k} | {c_:.1f} N·mm |\n" for k, c_ in s["compliance_Nmm"].items()) +
      "".join(f"| max displacement {k} | {d_:.4f} mm |\n" for k, d_ in s["tip_disp_mm"].items()) +
      (f"| printable STL | `{st.get('file')}`: {st['triangles']:,} triangles, watertight: {st['watertight']}, mesh mass {st['mass_g_ti64']} g |\n" if st else ""))
t = t.replace("RESULTS_BRACKET", br)
def anchors_table():
    A = R / "anchors"
    if not A.exists():
        return "(not run yet)"
    rows = ["| anchor | solver, element | finest mesh | target | got | error | Richardson extrapolation | verdict (bar) | source |",
            "|---|---|---|---|---|---|---|---|---|"]
    for f, label, solvers in (("nafems_le1", "LE1 elliptic membrane, σyy at D (MPa)", (("fenicsx", "FEniCSx P2 triangles"), ("ccx", "CalculiX CPS8"))),
                              ("nafems_le10", "LE10 thick plate, σyy at D (MPa)", (("fenicsx", "FEniCSx P2 tetrahedra"), ("ccx", "CalculiX C3D10")))):
        if not (A / f"{f}.json").exists():
            continue
        d = json.loads((A / f"{f}.json").read_text())
        last = d["rows"][-1]
        for key, name in solvers:
            x = d[key]
            dofs = last[f"{key}_dofs"]
            ext = f"{x['extrapolated']:.3f} (order {x['observed_order']:.2f})" if x["extrapolated"] is not None else "–"
            rows.append(f"| {label} | {name} | h = {last['h']} m, {dofs:,} dofs | {d['target']} | {x['got']:.3f} | {x['err_pct']:+.2f} % | {ext} | "
                        f"**{x['verdict']}** (< {d['bar_pct']:g} %) | {d['source'].split(';')[0]} |")
    if (A / "cantilever_ccx.json").exists():
        d = json.loads((A / "cantilever_ccx.json").read_text())
        t, last = d["targets"], d["rows"][-1]
        for key, label, tt, scale, unit in (("deflection", "Cantilever L/h = 20, tip deflection", "deflection_Timoshenko_m", 1e3, "mm"),
                                            ("f1", "Cantilever L/h = 20, 1st bending frequency", "f1_Timoshenko_hz", 1, "Hz")):
            x = d[key]
            eb = t["deflection_EB_m" if key == "deflection" else "f1_EB_hz"] * scale
            ext = f"{x['extrapolated'] * scale:.4f} (order {x['observed_order']:.2f})" if x["extrapolated"] is not None else "–"
            rows.append(f"| {label} ({unit}) | CalculiX C3D10 | h = {last['h']} m, {last['dofs']:,} dofs | {t[tt] * scale:.4f} Timoshenko ({eb:.4f} Euler–Bernoulli) | "
                        f"{x['got'] * scale:.4f} | {x['err_vs_timoshenko_pct']:+.2f} % ({x['err_vs_eb_pct']:+.2f} % vs E–B) | {ext} | "
                        f"**{x['verdict']}** (< {d['bar_pct']:g} %) | beam theory: Cowper (1966) κ, Blevins (1979) Table 8-1 |")
    conv = []
    for f in ("nafems_le1", "nafems_le10"):
        if (A / f"{f}.json").exists():
            d = json.loads((A / f"{f}.json").read_text())
            conv.append(f"\n{d['anchor']}, mesh convergence (σyy at D, MPa):\n\n| h (m) | FEniCSx | dofs | CalculiX | dofs |\n|---|---|---|---|---|\n" +
                        "\n".join(f"| {r['h']} | {r['fenicsx_syy']:.3f} | {r['fenicsx_dofs']:,} | {r['ccx_syy']:.3f} | {r['ccx_dofs']:,} |" for r in d["rows"]))
    if (A / "cantilever_ccx.json").exists():
        d = json.loads((A / "cantilever_ccx.json").read_text())
        conv.append("\nCantilever, mesh convergence (CalculiX C3D10):\n\n| h (m) | dofs | tip deflection (mm) | f1 (Hz) |\n|---|---|---|---|\n" +
                    "\n".join(f"| {r['h']} | {r['dofs']:,} | {r['tip_deflection_m'] * 1e3:.5f} | {r['freqs_hz'][0]:.4f} |" for r in d["rows"]))
    return "\n".join(rows) + "\n" + "\n".join(conv)


def reverify_table():
    f = R / "env_reverify.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text())
    meta = d.get("_meta", {})
    out = [f"**Re-verified in the `fea` qBraid environment** ({meta.get('date', '')}; numpy {meta.get('numpy')}, scipy {meta.get('scipy')}, "
           f"scikit-sparse {meta.get('scikit_sparse')}), against the stored reference runs:\n",
           "| case | port in the new env | stored reference | error | worst per-iteration difference | iterations | verdict (< 1 %) |",
           "|---|---|---|---|---|---|---|"]
    for k, x in d.items():
        if k.startswith("_"):
            continue
        out.append(f"| {k} | {x['got']:.4f} | {x['target']:.4f} | {x['err_pct']:+.1e} % | {x['max_history_diff_pct_matched_iters']:.1e} % | "
                   f"{x['iterations']} / {x['iterations_reference']} | **{x['verdict']}** |")
    out.append("\n`top88_mbb_300x100_ft2` was not rerun (46 min; its reference stopped at the compute cap). "
               "In this environment `top3d_60x20x4` no longer stops at iteration 135 on `change < 0.01`: it runs to the "
               "200-iteration cap like the reference. That early stop was round-off luck; the compliance agrees either way.")
    fr = d.get("_fresh_octave")
    if fr:
        out += ["", f"**Reference codes rerun** ({fr.get('octave')}; {fr.get('note')}):\n",
                "| case | fresh reference | stored reference | worst per-iteration difference | port vs fresh | layout max diff | verdict (< 1 %) |",
                "|---|---|---|---|---|---|---|"]
        for k, x in fr.items():
            if not isinstance(x, dict):
                continue
            out.append(f"| {k} | {x['compliance_fresh']:.4f} ({x['iterations_fresh']} it.) | {x['compliance_stored']:.4f} ({x['iterations_stored']} it.) | "
                       f"{x['max_history_diff_vs_stored_pct']:.1e} % | {x['port_vs_fresh_pct']:+.1e} % | {x['layout_max_abs_diff_port_vs_fresh']:.1e} | **{x['verdict']}** |")
        out.append("\nThe top88 reference runs reproduce bit for bit. The top3d reference does not reproduce exactly from run to run: "
                   "after iteration 56 the OC update oscillates and amplifies round-off. Rerun, it lands 0.18 % from its earlier "
                   "run, and the port stays within 0.19 % of both.")
    return "\n".join(out)


t = t.replace("RESULTS_ANCHORS", anchors_table())
t = t.replace("RESULTS_REVERIFY", reverify_table())

stamp = json.loads((R / "stamp.json").read_text()) if (R / "stamp.json").exists() else None
t = t.replace("STAMP", "**Verification stamp.** " + "; ".join(f"{k}: {x}" for k, x in stamp.items()) if stamp else "")
(Path(__file__).parent / "README.md").write_text(t)
print("README.md written")
