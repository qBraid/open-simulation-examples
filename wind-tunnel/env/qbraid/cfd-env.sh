# OpenFOAM v2412 environment for the qBraid `cfd` env, resolved from this file's location
# (<pyenv>/share/cfd/cfd-env.sh), so it survives relocation. Sourced by foam-exec and by
# bin/activate; the Python hook (cfd_runtime.py) sets the same variables for kernels.
# Usage: . <pyenv>/share/cfd/cfd-env.sh [<pyenv>]
if [ -n "${1:-}" ]; then _cfd_pyenv=$1
else _cfd_pyenv=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd); fi
export CFD_PYENV="$_cfd_pyenv"
export CFD_FOAM="$_cfd_pyenv/share/cfd/foam"
export FOAM_API=2412
export WM_PROJECT=OpenFOAM WM_PROJECT_VERSION=v2412 WM_PROJECT_DIR="$CFD_FOAM"
export WM_ARCH=linux64 WM_COMPILER=Gcc WM_COMPILER_TYPE=system WM_COMPILER_LIB_ARCH=64
export WM_PRECISION_OPTION=DP WM_LABEL_SIZE=32 WM_LABEL_OPTION=Int32 WM_COMPILE_OPTION=Opt
export WM_OPTIONS=linux64GccDPInt32Opt WM_MPLIB=MPICH WM_DIR="$CFD_FOAM/wmake"
export FOAM_ETC="$CFD_FOAM/etc" FOAM_MPI=sys-mpich
export FOAM_APPBIN="$CFD_FOAM/bin" FOAM_SITE_APPBIN="$CFD_FOAM/bin" FOAM_USER_APPBIN="$CFD_FOAM/bin"
export FOAM_LIBBIN="$CFD_FOAM/lib" FOAM_SITE_LIBBIN="$CFD_FOAM/lib" FOAM_USER_LIBBIN="$CFD_FOAM/lib"
export FOAM_SRC="$CFD_FOAM/src" FOAM_APP="$CFD_FOAM/applications"
export FOAM_SOLVERS="$CFD_FOAM/applications/solvers" FOAM_UTILITIES="$CFD_FOAM/applications/utilities"
export FOAM_TUTORIALS="$CFD_FOAM/tutorials"
case ":$PATH:" in *":$_cfd_pyenv/bin:"*) ;; *) export PATH="$_cfd_pyenv/bin:$PATH" ;; esac
unset _cfd_pyenv
