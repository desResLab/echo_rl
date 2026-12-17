#!/bin/bash
# One-time setup of the Python environment on the CRC front end (about 5-10 minutes).
#   bash crc/setup_env.sh                         # creates ~/Private/echo_rl
#   VENV=/some/other/path bash crc/setup_env.sh   # elsewhere (then also export VENV before run_all.sh)
#   PYMOD=python/3.12 bash crc/setup_env.sh       # use a specific "module load" Python
set -eo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-$HOME/Private/echo_rl}

# Python >= 3.9. Prefer a module if one is requested or available; otherwise the system python3.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
if [ -n "${PYMOD:-}" ]; then
  module load "$PYMOD"
elif type module >/dev/null 2>&1 && module -t avail python 2>&1 | grep -q '^python'; then
  PYMOD=$(module -t avail python 2>&1 | grep '^python/3' | sort -V | tail -1 || true)
  [ -n "$PYMOD" ] && module load "$PYMOD" || PYMOD=""
fi
python3 -c 'import sys; assert sys.version_info >= (3, 9), sys.version' \
  || { echo "Python >= 3.9 needed; try: module avail python, then PYMOD=<name> bash crc/setup_env.sh"; exit 1; }
echo "Python: $(python3 --version)  module: ${PYMOD:-none}"

if [ -d "$VENV" ]; then
  echo "Environment $VENV already exists: reusing it (delete it first for a clean install)."
else
  python3 -m venv "$VENV"
fi
echo "${PYMOD:-}" > "$VENV/.echo_module"          # crc/env.sh loads the same module in every job
source "$VENV/bin/activate"
pip install --upgrade pip -q
pip install -q torch --index-url https://download.pytorch.org/whl/cpu    # CPU build (much smaller)
pip install -q -r requirements.txt
python -c "import torch, simpy, ortools, gymnasium, sklearn, scipy, pandas, openpyxl; print('imports OK, torch', torch.__version__)"
python tests/test_env.py
echo "Done. Environment: $VENV"
