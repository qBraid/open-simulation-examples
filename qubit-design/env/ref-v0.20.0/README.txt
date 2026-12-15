Palace v0.20.0 transmon_coarse reference (eig.csv, port-EPR.csv, port-Q.csv) from an
independent build: Palace v0.20.0 superbuild installed in ~/opt/palace-cpu (2026-12-13),
run on 4 MPI ranks of a qBraid pod with this repo's transmon_coarse.json settings.
Why it exists: Palace v0.20.0 shifts this case's frequencies by 1.9e-4 / 1.1e-4 from
the in-tree regression reference, which was not regenerated (Palace CI uses rtol 1e-2).
verify_env.sh checks the env against this file at validate.py's default tolerances, and
against Palace's in-tree reference at Palace's CI tolerance.
