#!/usr/bin/env bash
# Startet vLLM (OpenAI-kompatibel) mit dem NVFP4-Checkpoint von Kolibri 1.1 auf DGX Spark.
#
#   ./serve_kolibri_nvfp4.sh                    # Port 8000
#   PORT=8001 MAX_MODEL_LEN=65536 ./serve_kolibri_nvfp4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/output_models/Kolibri-1.1_nvfp4_kv_fp8_cast}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"

source "${HOME}/dgx-spark-vllm/vllm_env/bin/activate"
# Hebt die SM100/SM90-Sperre des aleph-alpha-inference-Plugins fuer GB10 (SM121) auf.
export PYTHONPATH="${SCRIPT_DIR}/vllm_patch${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export HF_HUB_OFFLINE=1
# FlashInfer kompiliert seine SM120-Kernel beim ersten Start; zu viele parallele nvcc-Jobs
# fuehren neben dem geladenen Modell zum OOM-Kill (Unified Memory).
export MAX_JOBS="${MAX_JOBS:-4}"

# GB10 (SM121): BF16-KV und kein Bounded Replay, da FA4 auf SM12x kein Paged KV kann
# (Details: vllm_patch/sitecustomize.py).
exec vllm serve "${MODEL_DIR}" \
  --served-model-name Kolibri-1.1-NVFP4 \
  --host 0.0.0.0 --port "${PORT}" \
  --tensor-parallel-size 1 \
  --kv-cache-dtype bfloat16 \
  --no-swa-bounded-replay \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --reasoning-parser kolibri1 \
  --tool-call-parser kolibri1 \
  --enable-auto-tool-choice
