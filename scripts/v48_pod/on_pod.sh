#!/usr/bin/env bash
# V48 Fold-0 on-pod runner. Dead-man 90 min. NO_SUBMIT. Never touch other pods.
set -euo pipefail
export USE_COMPILE=0 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
OUT="${OUT:-/workspace/preds/v48_hgdt_f0}"
DATA="${DATA:-/workspace/data}"
mkdir -p "$OUT" /workspace/logs/v48
POD_ID="${RUNPOD_POD_ID:-}"
echo "[v48] POD_ID=${POD_ID:-UNKNOWN} $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee /workspace/logs/v48/pod_boot.txt

if [[ -n "${POD_ID}" ]] && command -v runpodctl >/dev/null 2>&1 && [[ -n "${RUNPOD_API_KEY:-}" ]]; then
  ( sleep 5400 && echo "[deadman] remove $POD_ID" | tee -a /workspace/logs/v48/deadman.txt && runpodctl remove pod "$POD_ID" ) &
  echo $! > /workspace/logs/v48/deadman.pid
  echo "[v48] dead-man armed 5400s pid=$(cat /workspace/logs/v48/deadman.pid)"
else
  echo "[v48] WARN: dead-man not armed (need POD_ID+runpodctl+RUNPOD_API_KEY); local finally must terminate" | tee -a /workspace/logs/v48/pod_boot.txt
fi

if [[ ! -f "$DATA/train.csv" || ! -f "$DATA/test.csv" ]]; then
  echo "FATAL missing data" >&2
  exit 2
fi

python3 -u /workspace/hgdt_v2_cuda_fold0.py --data "$DATA" --out "$OUT" \
  2>&1 | tee /workspace/logs/v48/HGDT_F0.log
echo "[v48] trainer exit=$?" | tee -a /workspace/logs/v48/pod_boot.txt
