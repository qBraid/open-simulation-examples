"""Runtime hook for the qBraid `cfd` env (loaded by site-packages/zzz_cfd.pth).

Sets the OpenFOAM v2412 variables and puts <pyenv>/bin (the OpenFOAM/MPICH tool
dispatchers and this env's python) first on PATH, all resolved from sys.prefix, so
subprocess.run(["blockMesh"]) works from a kernel and the env survives relocation.
No LD_LIBRARY_PATH is needed: the conda binaries carry $ORIGIN-relative RPATHs, and
the X/GL libraries the pip libgmsh needs sit in <pyenv>/lib (its RUNPATH).
"""
import os
import sys


def setup():
    pyenv = sys.prefix
    foam = os.path.join(pyenv, "share", "cfd", "foam")
    if not os.path.isdir(foam):
        return
    e = os.environ
    e["CFD_PYENV"] = pyenv
    e["CFD_FOAM"] = foam
    e.update({
        "FOAM_API": "2412", "WM_PROJECT": "OpenFOAM", "WM_PROJECT_VERSION": "v2412",
        "WM_PROJECT_DIR": foam, "WM_ARCH": "linux64", "WM_COMPILER": "Gcc",
        "WM_COMPILER_TYPE": "system", "WM_COMPILER_LIB_ARCH": "64",
        "WM_PRECISION_OPTION": "DP", "WM_LABEL_SIZE": "32", "WM_LABEL_OPTION": "Int32",
        "WM_COMPILE_OPTION": "Opt", "WM_OPTIONS": "linux64GccDPInt32Opt",
        "WM_MPLIB": "MPICH", "WM_DIR": os.path.join(foam, "wmake"),
        "FOAM_ETC": os.path.join(foam, "etc"), "FOAM_MPI": "sys-mpich",
        "FOAM_SRC": os.path.join(foam, "src"), "FOAM_APP": os.path.join(foam, "applications"),
        "FOAM_SOLVERS": os.path.join(foam, "applications", "solvers"),
        "FOAM_UTILITIES": os.path.join(foam, "applications", "utilities"),
        "FOAM_TUTORIALS": os.path.join(foam, "tutorials"),
    })
    for k in ("FOAM_APPBIN", "FOAM_SITE_APPBIN", "FOAM_USER_APPBIN"):
        e[k] = os.path.join(foam, "bin")
    for k in ("FOAM_LIBBIN", "FOAM_SITE_LIBBIN", "FOAM_USER_LIBBIN"):
        e[k] = os.path.join(foam, "lib")
    bindir = os.path.join(pyenv, "bin")
    parts = [p for p in e.get("PATH", "").split(os.pathsep) if p and p != bindir]
    e["PATH"] = os.pathsep.join([bindir] + parts)
