#!/usr/bin/env bash
# V49.1 Fold-0 on-pod runner. Order: W1 → W3 → W2. Dead-man 9000s. NO_SUBMIT.
set -euo pipefail
export USE_COMPILE=0 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/workspace/.hf}"
OUT="${OUT:-/workspace/preds/v49_f0}"
DATA="${DATA:-/workspace/data}"
mkdir -p "$OUT" /workspace/logs/v49 "$HF_HOME"
POD_ID="${RUNPOD_POD_ID:-}"
echo "[v49] POD_ID=${POD_ID:-UNKNOWN} $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee /workspace/logs/v49/pod_boot.txt

if [[ -n "${POD_ID}" ]] && command -v runpodctl >/dev/null 2>&1 && [[ -n "${RUNPOD_API_KEY:-}" ]]; then
  ( sleep 9000 && echo "[deadman] remove $POD_ID" | tee -a /workspace/logs/v49/deadman.txt && runpodctl remove pod "$POD_ID" ) &
  echo $! > /workspace/logs/v49/deadman.pid
  echo "[v49] dead-man armed 9000s pid=$(cat /workspace/logs/v49/deadman.pid)"
else
  echo "[v49] WARN: dead-man not armed (need POD_ID+runpodctl+RUNPOD_API_KEY); local finally must terminate" | tee -a /workspace/logs/v49/pod_boot.txt
fi

cd /workspace
pip install -q pandas scikit-learn transformers tabpfn 2>/tmp/v49_pip.log || true

# Codex patch: W1 failure must not stop W3/W2; local launcher hard-kills by ~8500s.
set +e
echo "[v49] === Worker 1 TabPFN ===" | tee -a /workspace/logs/v49/pod_boot.txt
python3 -u /workspace/scripts/v49_sovereign_f0/worker_1_tabpfn35_f0.py --data "$DATA" --out "$OUT" \
  2>&1 | tee /workspace/logs/v49/W1_TABPFN.log
echo "[v49] W1 exit=$?" | tee -a /workspace/logs/v49/pod_boot.txt
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

echo "[v49] === Worker 3 gpt2_med ckpt field24 ===" | tee -a /workspace/logs/v49/pod_boot.txt
python3 -u /workspace/scripts/v49_sovereign_f0/worker_3_gpt2med_ckpt_field24_f0.py \
  --data "$DATA" --out "$OUT" --repo /workspace \
  --ckpt /workspace/ckpt/fold_0.pt \
  2>&1 | tee /workspace/logs/v49/W3_CKPT.log
echo "[v49] W3 exit=$?" | tee -a /workspace/logs/v49/pod_boot.txt
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

echo "[v49] === Worker 2 Target-Anywhere GPT-2 ===" | tee -a /workspace/logs/v49/pod_boot.txt
python3 -u /workspace/scripts/v49_sovereign_f0/worker_2_gpt2_target_anywhere_f0.py \
  --data "$DATA" --out "$OUT" --model gpt2 --epochs 4 --bs 16 --k 4 \
  2>&1 | tee /workspace/logs/v49/W2_GPT2_TA.log
echo "[v49] W2 exit=$?" | tee -a /workspace/logs/v49/pod_boot.txt
set -e

echo "[v49] ALL_WORKERS_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a /workspace/logs/v49/pod_boot.txt
touch "$OUT/DONE"
