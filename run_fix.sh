#!/usr/bin/env bash
# Corrected out-of-sample pricing (signs of the principal components aligned across rolling windows) and Figure 3.
set -e
cd "$(dirname "$0")"; PY="${PYTHON:-python3}"; R="$PWD/first_round"; C=03_code; O="$PWD/$C/results/fix_2026-12-22"; export PYTHONDONTWRITEBYTECODE=1
"$PY" $C/fix_2026-12-22/emp_i42_oos_aligned.py "$O" "$R/data" "$R/empirical/emp_i42.py"
"$PY" $C/fix_2026-12-22/make_fig3.py "$R" "$O/emp_i42_oos.json" "$O"
