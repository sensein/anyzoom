# Sourced by every anyzoom Slurm script. Set these before sbatch (or in ~/.config/anyzoom/env.sh):
#   ANYZOOM_ROOT  your directory on BCS group flash scratch, e.g. /orcd/scratch/bcs/<NNN>/$USER/anyzoom
#                 (orcd_storage.py in the orcd-remote skill lists the <NNN> you can write)
#   ANYZOOM_REPO  this checkout (default: the directory you ran sbatch from)
#   ANYZOOM_ENV   the uv environment (default: ~/orcd/scratch/envs/anyzoom, on personal flash scratch)
[ -f "$HOME/.config/anyzoom/env.sh" ] && . "$HOME/.config/anyzoom/env.sh"
: "${ANYZOOM_ROOT:?set ANYZOOM_ROOT to your directory on BCS scratch, e.g. /orcd/scratch/bcs/<NNN>/\$USER/anyzoom}"
case "$(readlink -f "$ANYZOOM_ROOT" 2>/dev/null || echo "$ANYZOOM_ROOT")" in
    /orcd/scratch/bcs/*|/orcd/compute/bcs/*) ;;
    *) echo "warning: ANYZOOM_ROOT=$ANYZOOM_ROOT is not on BCS group flash scratch" >&2 ;;
esac
export ANYZOOM_ROOT
export ANYZOOM_REPO=${ANYZOOM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
PERSONAL_SCRATCH=$(readlink -f "$HOME/orcd/scratch")
export ANYZOOM_ENV=${ANYZOOM_ENV:-$PERSONAL_SCRATCH/envs/anyzoom}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PERSONAL_SCRATCH/uv-cache} UV_LINK_MODE=hardlink UV_PROJECT_ENVIRONMENT=$ANYZOOM_ENV
export UV=${UV:-$HOME/.local/bin/uv}
export PY=$ANYZOOM_ENV/bin/python PYTHONUNBUFFERED=1
umask 027   # group-readable, closed to others
mkdir -p "$ANYZOOM_ROOT/logs"
echo "job ${SLURM_JOB_ID:-local} restart ${SLURM_RESTART_COUNT:-0} on $(hostname); repo $(git -C "$ANYZOOM_REPO" rev-parse --short HEAD 2>/dev/null)"
