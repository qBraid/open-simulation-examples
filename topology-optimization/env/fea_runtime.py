# fea_runtime.py -- startup hook of the qBraid "fea" environment.
#
# Installed into site-packages next to zzz_fea.pth, which holds one line:
#     import fea_runtime; fea_runtime.setup()
# A .pth import line runs at every interpreter start (sitecustomize.py does not:
# the Lab image ships its own). Every path is derived from sys.prefix, so the
# environment keeps working after `qbraid envs install` moves it to a new
# directory.
#
# The conda-forge libraries live in <prefix>/lib and conda binaries and
# extension modules find them through a relative RPATH ($ORIGIN/..). But the
# interpreter is the host's CPython 3.12, which has already loaded the host's
# libcrypto/libssl/libz/libexpat... A conda library that needs a newer one
# (conda libssl.so.3 wants OPENSSL_3.3.0; Ubuntu 24.04 ships 3.0) then fails:
#   OSError: libcrypto.so.3: version `OPENSSL_3.3.0' not found
# (seen first on `import gmsh`). What the hook does:
#   0. re-execs the interpreter once with <prefix>/lib first on
#      LD_LIBRARY_PATH, so the newer conda copies win from the first load (glibc
#      reads LD_LIBRARY_PATH only at process start). Argv comes from
#      /proc/self/cmdline so `python -m ...` and `-c` survive. In the re-executed
#      process the original LD_LIBRARY_PATH is put back into os.environ, so
#      host tools started from a notebook (git, ssh, ...) never see conda libs;
#      the linker keeps the value it read at start-up;
#   1. puts <prefix>/bin first on PATH, so subprocesses find ccx (CalculiX),
#      gmsh and mpiexec from this environment, also from a Jupyter kernel that
#      was started without activating the venv;
#   2. points the dolfinx/ffcx JIT at a C compiler that exists (the host gcc;
#      the conda gcc toolchain is stripped from the environment to save 1 GB);
#   3. exports FEA_ENV_PREFIX for scripts that want the prefix, and
#      QT_PLUGIN_PATH (Qt has the build prefix compiled in).
# setup() is idempotent per process (see the _DONE flag).
import os
import shutil
import sys


def _prepend(var, path):
    cur = os.environ.get(var, "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if path in parts:
        return
    os.environ[var] = os.pathsep.join([path] + parts)


_GUARD = "_FEA_REEXEC"
_ORIG = "_FEA_ORIG_LD_LIBRARY_PATH"
_UNSET = "__FEA_UNSET__"


def _reexec(libdir):
    if os.environ.get(_GUARD) == "1":
        # we are the re-executed process: hide our libdir from children again
        os.environ.pop(_GUARD, None)
        orig = os.environ.pop(_ORIG, _UNSET)
        if orig == _UNSET:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = orig
        return
    cur = os.environ.get("LD_LIBRARY_PATH")
    if cur and cur.split(os.pathsep)[0] == libdir:
        return  # already first (e.g. set by the user): nothing to do
    if os.environ.get("FEA_NO_REEXEC") == "1":
        return
    try:
        with open("/proc/self/cmdline", "rb") as f:
            raw = [a.decode() for a in f.read().split(b"\0") if a]
    except OSError:
        return
    if not raw:
        return
    os.environ[_GUARD] = "1"
    os.environ[_ORIG] = cur if cur is not None else _UNSET
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([libdir] + ([cur] if cur else []))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable] + raw[1:])
    except OSError:
        os.environ.pop(_GUARD, None)
        os.environ.pop(_ORIG, None)
        if cur is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = cur


_DONE = False


def setup():
    # Run once per process. Ubuntu's patched site.py processes a venv's
    # site-packages twice, so this .pth line runs twice in one interpreter.
    # Without the flag the second call no longer sees the re-exec guard (the
    # first call removed it) and re-execs again: an endless exec loop.
    global _DONE
    if _DONE:
        return
    _DONE = True
    prefix = sys.prefix
    bindir = os.path.join(prefix, "bin")
    if not os.path.isfile(os.path.join(bindir, "ccx")):
        return  # not the fea env (or a broken copy): do nothing
    _reexec(os.path.join(prefix, "lib"))
    _prepend("PATH", bindir)
    os.environ["FEA_ENV_PREFIX"] = prefix
    # Qt (PySide6, pulled in by matplotlib/vtk) has the build prefix compiled in.
    qtp = os.path.join(prefix, "lib", "qt6", "plugins")
    if "QT_PLUGIN_PATH" not in os.environ and os.path.isdir(qtp):
        os.environ["QT_PLUGIN_PATH"] = qtp
    # cffi (used by the FEniCSx JIT) compiles with sysconfig's CC unless CC is
    # set. Keep a user's CC; otherwise make sure the default exists.
    if "CC" not in os.environ:
        import sysconfig
        cc = (sysconfig.get_config_var("CC") or "").split()
        if not cc or shutil.which(cc[0]) is None:
            for cand in ("gcc", "cc", "clang"):
                if shutil.which(cand):
                    os.environ["CC"] = cand
                    break
