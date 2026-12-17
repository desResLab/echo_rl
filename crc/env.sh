# Sourced by every job. The environment is created once with: bash crc/setup_env.sh
VENV=${VENV:-$HOME/Private/echo_rl}
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
if [ -s "$VENV/.echo_module" ] && type module >/dev/null 2>&1; then module load "$(cat "$VENV/.echo_module")"; fi
source "$VENV/bin/activate"
export OMP_NUM_THREADS=${NSLOTS:-1}
export PYTHONUNBUFFERED=1
if [ -n "${SGE_O_WORKDIR:-}" ]; then cd "$SGE_O_WORKDIR"; fi
