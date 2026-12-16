#!/usr/bin/env bash
# Option A: no action here starts or rewrites old G.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
action="${1:-help}"
if [[ "$action" != compare-runs && $# -gt 1 ]]; then
  printf 'Pass one action and configure paths through the environment.\n' >&2; exit 2
fi
case "$action" in
  prepare-k|t-smoke|k-smoke|t-clean|k-clean|t-resume|k-resume|smoke-tk|clean-tk)
    if [[ -z "${INPUT_ROOT:-}" ]]; then printf 'Set INPUT_ROOT to the registered v1.8 bundle.\n' >&2; exit 2; fi ;;
esac
if [[ "$action" != help && "$action" != compare-runs ]]; then
  if [[ -z "${LH_RUN_ROOT:-}" ]]; then printf 'Set LH_RUN_ROOT to the new T/K output.\n' >&2; exit 2; fi
  if [[ "$LH_RUN_ROOT" == "${LH_OLD_G_ROOT:-/data/260010171/results/lm-head-m16-20261125}" || -d "$LH_RUN_ROOT/G" ]]; then
    printf 'v2 actions cannot write a root containing the old G results.\n' >&2; exit 2
  fi
fi
case "$action" in
  *smoke*|*clean*|*resume*)
    if [[ "${NANOGPT_SWANLAB:-1}" == 1 && -z "${SWANLAB_API_KEY:-}" ]]; then
      printf 'SwanLab credentials missing; fix the environment, preserve the experiment settings.\n' >&2; exit 75
    fi
    first_gpu="${GPUS:-0,1,2,3}"; first_gpu="${first_gpu%%,*}"
    if ! CUDA_VISIBLE_DEVICES="$first_gpu" "${PYTHON:-python}" -c 'import torch; from nanogpt_noise.lm_head.kernels import triton_ready; raise SystemExit(0 if torch.cuda.is_available() and triton_ready(torch.device("cuda",0)) else 75)'; then
      printf 'T/K Triton preflight failed; fix the environment before training.\n' >&2; exit 75
    fi ;;
esac
case "$action" in
  prepare-k) exec bash scripts/run_lm_head_h100.sh prepare-k ;;
  t-smoke|k-smoke|t-clean|k-clean|t-resume|k-resume)
    objective="${action%%-*}"
    export OBJECTIVE="${objective^^}"
    operation="${action#*-}"
    if [[ "$operation" == resume ]]; then export LH_PHASE=clean; fi
    exec bash scripts/run_lm_head_h100.sh "$operation" ;;
  smoke-tk|clean-tk)
    operation="${action%-tk}"
    OBJECTIVE=T bash scripts/run_lm_head_h100.sh "$operation"
    if [[ -z "${K_STATISTICS:-}" ]]; then
      printf 'T finished; K has no approved statistics, so K is stopped.\n' >&2
      exit 3
    fi
    OBJECTIVE=K bash scripts/run_lm_head_h100.sh "$operation" ;;
  compare-runs)
    shift
    exec "${PYTHON:-python}" -m nanogpt_noise.lm_head compare-runs "$@" ;;
  status|pause)
    exec "${PYTHON:-python}" -m nanogpt_noise.lm_head "$action" --run-root "$LH_RUN_ROOT" ;;
  help)
    printf '%s\n' 'LH-K-ACCEPT-v2 local release candidate; not pushed.' \
      'Actions: prepare-k t-smoke k-smoke t-clean k-clean t-resume k-resume smoke-tk clean-tk status pause compare-runs' \
      'Old G stays read-only. No G or grid action. K rejection does not prevent explicit T actions.' ;;
  *) printf 'Unknown v2 action: %s\n' "$action" >&2; exit 2 ;;
esac
