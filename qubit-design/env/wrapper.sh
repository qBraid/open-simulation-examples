#!/bin/sh
# qBraid "palace" env launcher: wires the bundled Palace + Open MPI, then runs the tool.
# Installed as <pyenv>/bin/{palace,mpirun,mpiexec,ompi_info}; resolves paths at runtime.
pyenv=$(cd "$(dirname "$0")/.." && pwd -P)
_palace_here="$pyenv/share/palace"
. "$_palace_here/palace-env.sh"
exec "$pyenv/share/palace/bin/$(basename "$0")" "$@"
