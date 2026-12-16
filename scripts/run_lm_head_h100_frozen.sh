#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/lm_head_accept_v2.env.example

# Check the existing G identity and the registered input before opening a pool.
"$PYTHON" - "$LH_OLD_G_ROOT" "$INPUT_ROOT" "$LH_RUN_ROOT" "$LH_CURVATURE_ROOT" "$LH_COMPARISON_ROOT" <<'PY'
from pathlib import Path
import sys
from nanogpt_noise.artifacts import read_json
from nanogpt_noise.lm_head.comparison import checked_root, source_identity, PROTECTED
from nanogpt_noise.lm_head.runner import input_identity

paths = [Path(value).resolve() for value in sys.argv[1:]]
for index, path in enumerate(paths):
    if any(path == other or path in other.parents or other in path.parents
           for other in paths[:index]):
        raise SystemExit('Input, old G and the three output trees must be separate.')

old = read_json(Path(sys.argv[1]) / 'lm_head_run.json')
baseline = read_json(Path('docs/experiments/lm-head-only/20261209-accept-v2/reference-code-58c7511.json'))
new = source_identity(Path.cwd())
if any(new['files'][name] != baseline['files'][name] for name in PROTECTED):
    raise SystemExit('Protected training source differs from 58c7511.')
inputs = input_identity(sys.argv[2])
if (old.get('code') != baseline['sha256'] or old.get('input_id') != inputs['id']
        or old.get('micro') != 16 or old.get('test') is not False
        or old.get('scope') != 'lm_head_only'):
    raise SystemExit('Old G and registered input identities do not match the frozen Option A baseline.')
checked_root(sys.argv[1], ('G',), baseline, test=False)
print('Verified old G source and shared input identity:', inputs['id'])
PY

run=(bash scripts/run_lm_head_v2.sh)
status=0
"${run[@]}" prepare-k || status=$?
case "$status" in
  0) export K_STATISTICS="$LH_CURVATURE_ROOT/init-check-131072-fit-b10/K-approved.pt"
     test -f "$K_STATISTICS" ;;
  3) unset K_STATISTICS
     printf 'K scientific gate rejected. Continuing T only.\n' ;;
  *) exit "$status" ;;
esac

"${run[@]}" t-smoke
if [[ "$status" == 0 ]]; then "${run[@]}" k-smoke; fi
"${run[@]}" t-resume
if [[ "$status" == 3 ]]; then
  printf 'T clean complete. Three-objective comparison unavailable because K was rejected.\n'
  exit 3
fi
"${run[@]}" k-resume
"${run[@]}" compare-runs --g-root "$LH_OLD_G_ROOT" --tk-root "$LH_RUN_ROOT" \
  --output "$LH_COMPARISON_ROOT"
cat "$LH_COMPARISON_ROOT/comparison.json"
