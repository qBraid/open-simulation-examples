#!/usr/bin/env bash
# pack_into_qbraid_env.sh -- turn a conda-forge prefix into the qBraid "fea" env.
#
#   1. micromamba create -y -p /tmp/fea-build/env --file fea-linux-64.lock.txt
#   2. qbraid envs create -n fea -k "Python 3 [fea]" -y
#   3. pack_into_qbraid_env.sh /tmp/fea-build/env ~/.qbraid/environments/fea_<id>
#
# The qBraid env is a venv whose bin/python is the host CPython 3.12 (qBraid
# install re-links it to the host interpreter anyway). We copy the conda
# prefix's lib/, bin/, share/, etc/ and site-packages over the venv: conda
# extension modules are ABI-compatible with any CPython 3.12 and find their
# libraries in <pyenv>/lib through relative RPATHs.
#
# Trimmed on purpose (about 1.3 GB): the conda C/C++ toolchain that
# fenics-dolfinx pulls in (gcc_impl, sysroot, binutils, *-devel) -- the FEniCSx
# JIT uses the host gcc instead; LLVM/libclang (only the shiboken6 generator
# needs them); boost headers; the conda Python interpreter and its stdlib
# (the host interpreter is used); C/C++ headers and static libraries.
set -euo pipefail
SRC="${1:?conda prefix}"; ENVDIR="${2:?~/.qbraid/environments/fea_<id>}"
PYENV="$ENVDIR/pyenv"; HERE="$(cd "$(dirname "$0")" && pwd)"
SP="$PYENV/lib/python3.12/site-packages"
[ -e "$PYENV/pyvenv.cfg" ] || { echo "no venv at $PYENV"; exit 1; }

DROP_PKGS="python binutils_impl_linux-64 binutils conda-gcc-specs gcc gcc_impl_linux-64
 gcc_linux-64 kernel-headers_linux-64 libgcc-devel_linux-64 libstdcxx-devel_linux-64
 libsanitizer sysroot_linux-64 libboost-headers libboost-devel libllvm23 libclang-cpp23.1
 libclang13 pkg-config"

echo ">> [1] file list to skip"
SKIP=/tmp/fea-pack-skip.txt
python3 - "$SRC" "$DROP_PKGS" > "$SKIP" <<'PY'
import glob, json, os, sys
src, drop = sys.argv[1], set(sys.argv[2].split())
for f in glob.glob(os.path.join(src, "conda-meta", "*.json")):
    d = json.load(open(f))
    if d["name"] in drop:
        print("/conda-meta/" + os.path.basename(f))
        for p in d.get("files", []):
            if p.startswith("lib/python3.12/site-packages/"):
                continue          # keep anything a dropped package put in site-packages
            print("/" + p)
PY
# headers, static libs, the generator binary, docs
printf '%s\n' /include/ /bin/shiboken6 /share/doc/ /share/man/ /share/info/ \
  /x86_64-conda-linux-gnu/ /libexec/gcc/ /lib/gcc/ /compiler_compat/ \
  /bin/python /bin/python3 /bin/python3.12 >> "$SKIP"

echo ">> [2] replace the venv's site-packages with conda's"
rm -rf "$SP"; mkdir -p "$SP"
python3 - "$SRC" "$PYENV" "$SKIP" <<'PY'
# copy SRC -> PYENV, preserving symlinks and modes, minus the skip list and *.a;
# of lib/python3.12 only site-packages is kept (the host interpreter brings its stdlib)
import os, shutil, sys
src, dst, skip = sys.argv[1], sys.argv[2], sys.argv[3]
files, dirs = set(), []
for line in open(skip):
    line = line.strip()
    if line.endswith("/"): dirs.append(line.rstrip("/"))
    elif line: files.add(line)
keep_py = "/lib/python3.12/site-packages"
n = 0
for root, dnames, fnames in os.walk(src):
    rel = root[len(src):] or "/"
    for d in list(dnames):
        r = (rel.rstrip("/") + "/" + d)
        if r in dirs or (r.startswith("/lib/python3.12") and not (keep_py.startswith(r) or r.startswith(keep_py))):
            dnames.remove(d); continue
        p = os.path.join(root, d)
        if os.path.islink(p):            # symlinked dir: copy the link itself
            dnames.remove(d); fnames.append(d)
    os.makedirs(dst + rel, exist_ok=True)
    for f in fnames:
        r = rel.rstrip("/") + "/" + f
        if r in files or f.endswith(".a"):
            continue
        s, t = os.path.join(root, f), dst + r
        if os.path.lexists(t):
            os.remove(t)
        if os.path.islink(s):
            os.symlink(os.readlink(s), t)
        else:
            shutil.copy2(s, t)
        n += 1
print("copied", n, "files")
PY
rm -f "$PYENV"/bin/python3-config "$PYENV"/bin/python3.12-config "$PYENV"/bin/idle3* \
      "$PYENV"/bin/pydoc* "$PYENV"/bin/2to3*

echo ">> [3] relocatable scripts (self-locating shebangs, relative qt6.conf)"
python3 "$HERE/relocate_fixups.py" "$PYENV"

echo ">> [4] startup hook"
cp "$HERE/fea_runtime.py" "$SP/"
echo "import fea_runtime; fea_runtime.setup()" > "$SP/zzz_fea.pth"

echo ">> [5] size"
du -sh "$PYENV"
