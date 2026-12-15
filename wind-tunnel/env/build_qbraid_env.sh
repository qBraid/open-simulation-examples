#!/usr/bin/env bash
# Bundle OpenFOAM v2412 (+ MPICH, gmsh native libs) from conda-forge into a qBraid env.
#
#   qbraid envs create -n cfd -k "Python 3 [cfd]" -r wind-tunnel/env/requirements-qbraid.txt -y
#   bash wind-tunnel/env/build_qbraid_env.sh ~/.qbraid/environments/cfd_<id>/pyenv
#
# Needs micromamba (MICROMAMBA=..., default: on PATH). Scratch goes to /tmp, not $HOME.
set -euo pipefail
PYENV=$(cd -P -- "$1" && pwd)
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
MM=${MICROMAMBA:-micromamba}
NATIVE=${NATIVE:-/tmp/cfd-native}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-/tmp/mamba-cfd}
SHARE="$PYENV/share/cfd"; FOAM="$SHARE/foam"

# 1. native prefix, copied in (binaries carry $ORIGIN-relative RPATHs)
[ -x "$NATIVE/bin/simpleFoam" ] || "$MM" create -y -p "$NATIVE" -f "$HERE/environment-native.yml"
rm -rf "$FOAM"; mkdir -p "$SHARE"; cp -a "$NATIVE/." "$FOAM/"
rm -rf "$FOAM/pkgs" "$FOAM/share/doc" "$FOAM/man" "$FOAM/share/man"

# 2. trap fix: binaries' RPATH is $ORIGIN/../lib:$ORIGIN/../lib/sys-mpich:$ORIGIN/../lib/dummy, but
#    the package ships lib/mpich-3.3 and no lib/sys-mpich, so the dummy Pstream wins and
#    "-parallel" dies. A relative symlink makes the MPICH Pstream resolve first (serial is unaffected).
ln -sfn mpich-3.3 "$FOAM/lib/sys-mpich"

# 3. gmsh: the pip wheel's libgmsh NEEDs libGLU/libXcursor/libXft/libXinerama, which the qBraid
#    image lacks. Its RUNPATH is $ORIGIN/../lib (= <pyenv>/lib), so copy conda-forge's builds there.
#    Do NOT use conda-forge's libgmsh instead: it pulls conda libcurl, which needs OPENSSL_3.2.0,
#    and in a Jupyter kernel the system libssl.so.3 (3.0) is already loaded, so `import gmsh` fails.
for l in libGLU.so.1 libOpenGL.so.0 libXcursor.so.1 libXft.so.2 libXinerama.so.1; do
  cp -L "$FOAM/lib/$l" "$PYENV/lib/$l"
done

SITE=$("$PYENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')

# 4. tool dispatchers: pyenv/bin/<tool> -> ../share/cfd/foam-exec (relative symlinks)
install -m 755 "$HERE/qbraid/foam-exec" "$SHARE/foam-exec"
install -m 644 "$HERE/qbraid/cfd-env.sh" "$SHARE/cfd-env.sh"
"$PYENV/bin/python" - "$FOAM" "$PYENV/bin" <<'PY'
import glob, json, os, sys
foam, bindir = sys.argv[1:]
names = set()
for pat in ("openfoam-*", "mpich-*"):
    for f in glob.glob(os.path.join(foam, "conda-meta", pat + ".json")):
        names |= {p[4:] for p in json.load(open(f))["files"] if p.startswith("bin/") and "/" not in p[4:]}
n = 0
for name in sorted(names):
    dst = os.path.join(bindir, name)
    if os.path.lexists(dst) and not os.path.islink(dst):
        print("skip (exists in venv):", name); continue
    if os.path.lexists(dst): os.remove(dst)
    os.symlink("../share/cfd/foam-exec", dst); n += 1
print(f"linked {n} OpenFOAM/MPICH tools into {bindir}")
PY

# 5. Python hook (kernels, subprocess) and shell activation
install -m 644 "$HERE/qbraid/cfd_runtime.py" "$SITE/cfd_runtime.py"
echo "import cfd_runtime; cfd_runtime.setup()" > "$SITE/zzz_cfd.pth"
if ! grep -q 'share/cfd/cfd-env.sh' "$PYENV/bin/activate"; then cat >> "$PYENV/bin/activate" <<'SH'

# cfd: OpenFOAM v2412 variables, resolved from this script's location (relocatable)
if [ -n "${BASH_SOURCE:-}" ]; then _cfd_bin=$(dirname -- "${BASH_SOURCE[0]}"); else _cfd_bin="$VIRTUAL_ENV/bin"; fi
if [ -f "$_cfd_bin/../share/cfd/cfd-env.sh" ]; then . "$_cfd_bin/../share/cfd/cfd-env.sh" "$(cd -P -- "$_cfd_bin/.." && pwd)"; fi
unset _cfd_bin
SH
fi
du -sh "$PYENV"
