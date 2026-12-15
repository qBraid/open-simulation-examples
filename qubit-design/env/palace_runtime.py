# Runtime hook for the qBraid "palace" environment, loaded by zzz_palace.pth at
# every interpreter start (Jupyter kernel, python -c, pip ...). It puts the bundled
# Palace and Open MPI on PATH and sets single-node MPI defaults, all resolved from
# sys.prefix so the environment survives relocation. No LD_LIBRARY_PATH is needed:
# palace-x86_64.bin and the bundled libraries carry $ORIGIN-relative RUNPATHs.
import os
import sys


def setup():
    home = os.path.join(sys.prefix, "share", "palace")
    if not os.path.isdir(os.path.join(home, "bin")):
        return
    env = os.environ
    env["PALACE_HOME"] = home
    # Open MPI, PMIx and PRRTE each bake in their build prefix; these relocate all three.
    for k in ("OPAL_PREFIX", "PMIX_PREFIX", "PRTE_PREFIX"):
        env[k] = home
    path = env.get("PATH", "").split(os.pathsep)
    for d in (os.path.join(sys.prefix, "bin"), os.path.join(home, "bin")):
        if d not in path:
            path.insert(0, d)
    env["PATH"] = os.pathsep.join(p for p in path if p)
    try:
        with open(os.path.join(home, "etc", "palace-mpi.env")) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env.setdefault(k.strip(), v.strip())
    except OSError:
        pass
