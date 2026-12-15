# Source to wire the bundled Palace + Open MPI into a POSIX shell.
# Everything is resolved relative to this file, so the environment is relocatable.
# Usage (bash/zsh):  . <pyenv>/share/palace/palace-env.sh
# (dash cannot locate a sourced file; set _palace_here=<pyenv>/share/palace first.)
_palace_here=${_palace_here:-$(cd "$(dirname "${BASH_SOURCE:-$0}")" && pwd -P)}
export PALACE_HOME="$_palace_here"
# Open MPI, PMIx and PRRTE each bake in their build prefix; these relocate all three.
export OPAL_PREFIX="$_palace_here" PMIX_PREFIX="$_palace_here" PRTE_PREFIX="$_palace_here"
case ":$PATH:" in *":$_palace_here/bin:"*) ;; *) export PATH="$_palace_here/bin:$PATH" ;; esac
while IFS='=' read -r _k _v; do
  case "$_k" in ''|\#*) continue ;; esac
  eval "[ -n \"\${$_k+x}\" ] || export $_k=\"\$_v\""
done < "$_palace_here/etc/palace-mpi.env"
unset _k _v _palace_here
