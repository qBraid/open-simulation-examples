#!/usr/bin/env bash
# Re-verify the qBraid "palace" environment: Palace's transmon (coarse) eigenmode
# example -> 8 checks (a) against an independent Palace v0.20.0 build at validate.py's
# tolerances (f 1e-4) and (b) against Palace's in-tree regression reference at Palace's
# own CI tolerance (rtol 1e-2) -> EPR Hamiltonian -> dynamics. The strict 1e-4 check
# against the in-tree reference is recorded too, but is informational: v0.20.0 moved
# this case by ~2e-4 and the reference was not regenerated (see validate.py).
# Uses only the env (palace, mpirun and python from <pyenv>/bin).
#
#   PY      : the env's python (default: python on PATH, i.e. an activated env)
#   NP      : MPI ranks (default 2)
#   RUNDIR  : scratch for the Palace run (default /tmp/runs/palace-env)
#   OUT     : results directory (default ../results/palace-env)
#   REUSE=1 : skip the Palace run if $RUNDIR already holds its output
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
NP=${NP:-2}
RUNDIR=${RUNDIR:-/tmp/runs/palace-env}
OUT=${OUT:-$HERE/../results/palace-env}
PYBIN=$(cd "$(dirname "$(command -v "$PY")")" && pwd)
PALACE_HOME=$("$PY" -c 'import os; print(os.environ["PALACE_HOME"])')
EX="$PALACE_HOME/examples/transmon"

mkdir -p "$RUNDIR/mesh" "$OUT/palace_csv"
POST="$RUNDIR/postpro/transmon_coarse"
if [ "${REUSE:-0}" = 1 ] && [ -f "$POST/eig.csv" ]; then
  echo "reusing $POST"
else
  cp "$EX/mesh/transmon.msh2" "$RUNDIR/mesh/"
  cp "$HERE/../transmon_coarse.json" "$RUNDIR/"
  t0=$(date +%s)
  ( cd "$RUNDIR" && "$PYBIN/palace" -np "$NP" transmon_coarse.json > run.log 2>&1 )
  t1=$(date +%s)
  echo "palace -np $NP: $((t1 - t0)) s"
  echo "wall_s=$((t1 - t0)) np=$NP" > "$OUT/run_wall.txt"
fi

cd "$HERE/.."
PREF="Palace v0.20.0 in-tree test/data/regression/ref/transmon/transmon_coarse (unchanged since v0.18.1)"
"$PY" validate.py "$POST" "$EX/ref-v0.20.0" "$OUT/validation.json" \
  "independent Palace v0.20.0 build (env/ref-v0.20.0), validate.py default tolerances"
"$PY" validate.py "$POST" "$EX/ref/transmon_coarse" "$OUT/validation_palace_ci.json" \
  "$PREF, Palace CI tolerance rtol 1e-2" 1e-2
"$PY" validate.py "$POST" "$EX/ref/transmon_coarse" "$OUT/validation_palace_ref_strict.json" \
  "$PREF, validate.py default tolerances (informational)" || echo "(strict check vs in-tree reference: informational, see validate.py)"
cp "$POST"/*.csv "$OUT/palace_csv/"
"$PY" derive_hamiltonian.py "$POST" transmon_coarse.json "$OUT/hamiltonian.json"
"$PY" simulate_dynamics.py "$OUT/hamiltonian.json" "$OUT/dynamics.json"
echo "VERIFY_ENV OK"
