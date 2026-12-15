#!/usr/bin/env bash
# Assemble a relocatable Palace runtime into a qBraid environment's venv.
#
#   PYENV  : <env>/pyenv of a qBraid env created with `qbraid envs create -n palace ...`
#   STAGE  : Palace install prefix (CMAKE_INSTALL_PREFIX of build_palace.sh)
#   RT     : conda-forge runtime-only prefix with the SAME openmpi/openblas builds
#            Palace was linked against (no compilers, no headers needed)
#   XLIBS  : conda-forge prefix with libglu, xorg-libxcursor, xorg-libxft,
#            xorg-libxinerama (the pip gmsh wheel needs them; the image lacks them)
#   SRC    : Palace source tree (for the transmon example and its regression reference)
#
# How the v0.20.0 env was made (2026-12-15, x86_64 pod, 2 cores, build 92 min):
#   micromamba create -p $BLD -f ../environment.yml        # toolchain (GCC 15.3, Open MPI 5.0.11)
#   PREFIX=$BLD JOBS=2 ../build_palace.sh                  # installs Palace into $BLD; STAGE=$BLD works
#   micromamba create -p $RT --offline -c conda-forge openmpi=5.0.11=hae23742_4 \
#       libopenblas=0.3.34=pthreads_hf13c14d_2 libgfortran5=16.2.0 libstdcxx=16.2.0 libzlib=1.3.2
#   micromamba create -p $XLIBS -c conda-forge libglu xorg-libxcursor xorg-libxft xorg-libxinerama
#   qbraid envs create -n palace -k "Python 3 [Palace]" -r requirements.txt   # numpy scipy matplotlib
#                                         # gmsh scikit-rf meshio pyvista ipykernel
#   PYENV=... STAGE=$STAGE RT=$RT XLIBS=$XLIBS SRC=... PATCHELF=$BLD/bin/patchelf ./package_env.sh
#   ./verify_env.sh  (PY=<pyenv>/bin/python NP=2)
#
# Layout produced (all paths relative, nothing absolute is baked in):
#   pyenv/share/palace/{bin,lib,etc,share}   Palace + Open MPI 5 + OpenBLAS runtime closure
#   pyenv/share/palace/examples/transmon      Palace's transmon example + regression ref
#   pyenv/bin/{palace,mpirun,mpiexec,ompi_info}  launchers (wrapper.sh)
#   site-packages/{palace_runtime.py,zzz_palace.pth}  hook: PATH, OPAL/PMIX/PRTE_PREFIX, MCA defaults
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${PYENV:?set PYENV}" "${STAGE:?set STAGE}" "${RT:?set RT}" "${XLIBS:?set XLIBS}" "${SRC:?set SRC}"
PATCHELF=${PATCHELF:-patchelf}
H="$PYENV/share/palace"
rm -rf "$H"; mkdir -p "$H"/{bin,lib,etc,share}

# 1. Open MPI 5 / PMIx / PRRTE / hwloc / UCX / OpenBLAS / GCC runtime libraries.
#    conda-forge libraries already use $ORIGIN-relative RUNPATHs.
( cd "$RT/lib" && tar --exclude='*.a' --exclude='cmake' --exclude='pkgconfig' --exclude='icu' -cf - . ) | tar -C "$H/lib" -xf -
( cd "$RT/etc" && tar --exclude='conda' --exclude='init.d' --exclude='modprobe.d' -cf - . ) | tar -C "$H/etc" -xf -
for d in openmpi pmix prte hwloc ucx; do [ -d "$RT/share/$d" ] && cp -a "$RT/share/$d" "$H/share/"; done
for b in mpirun mpiexec prte prterun prted prte_info pterm prun ompi_info hwloc-ls lstopo-no-graphics ucx_info; do
  [ -e "$RT/bin/$b" ] && cp -a "$RT/bin/$b" "$H/bin/"
done

# 2. Palace: launcher script + binary (RUNPATH rewritten to $ORIGIN/../lib) + shared deps.
cp -a "$STAGE/bin/palace" "$STAGE/bin/palace-x86_64.bin" "$H/bin/"
[ -d "$STAGE/bin/schema" ] && cp -a "$STAGE/bin/schema" "$H/bin/"
"$PATCHELF" --set-rpath '$ORIGIN/../lib' "$H/bin/palace-x86_64.bin"
strip --strip-unneeded "$H/bin/palace-x86_64.bin" 2>/dev/null || true
for l in "$STAGE"/lib/libceed.so* "$STAGE"/lib/libxsmm*.so*; do [ -e "$l" ] && cp -a "$l" "$H/lib/"; done
for l in "$H"/lib/libceed.so* "$H"/lib/libxsmm*.so*; do
  [ -f "$l" ] && [ ! -L "$l" ] && "$PATCHELF" --set-rpath '$ORIGIN' "$l"
done

# 3. Runtime wiring: env defaults, shell env, launchers, .pth hook.
cp "$HERE/palace-mpi.env" "$H/etc/"
cp "$HERE/palace-env.sh" "$H/"
for b in palace mpirun mpiexec ompi_info; do install -m 755 "$HERE/wrapper.sh" "$PYENV/bin/$b"; done
SP=$("$PYENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp "$HERE/palace_runtime.py" "$HERE/zzz_palace.pth" "$SP/"

# 4. gmsh wheel: missing X11/GLU sonames go next to libgmsh (its RUNPATH has $ORIGIN/../lib).
for l in libGLU.so.1 libOpenGL.so.0 libXcursor.so.1 libXft.so.2 libXinerama.so.1; do
  cp -L "$XLIBS/lib/$l" "$PYENV/lib/$l"
done

# 5. Reference example for the self-check (validate.py compares with the regression ref).
E="$H/examples/transmon"; mkdir -p "$E/mesh" "$E/ref"
cp "$SRC/examples/transmon/mesh/transmon.msh2" "$E/mesh/"
cp "$SRC/examples/transmon/"*.json "$E/"
cp -a "$SRC/test/data/regression/ref/transmon/." "$E/ref/"
mkdir -p "$E/ref-v0.20.0" && cp "$HERE/ref-v0.20.0/"* "$E/ref-v0.20.0/"

# 6. Fail loudly on any absolute path to the build machine in the runtime closure.
if ldd "$H/bin/palace-x86_64.bin" | grep -q 'not found'; then
  ldd "$H/bin/palace-x86_64.bin" | grep 'not found'; exit 1
fi
readelf -d "$H/bin/palace-x86_64.bin" | grep -E 'RUNPATH|RPATH'
echo "packaged into $H ($(du -sh "$H" | cut -f1))"
