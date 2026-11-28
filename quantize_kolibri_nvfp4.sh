#!/usr/bin/env bash
# NVFP4-PTQ von Aleph-Alpha/Kolibri-1.1 mit NVIDIA ModelOpt 0.48.0 auf DGX Spark (GB10).
#
#   ./quantize_kolibri_nvfp4.sh          # Quantisierung + Export
#   ./quantize_kolibri_nvfp4.sh check    # nur Setup pruefen (kein Gewichts-Download)
#
# Optionale Umgebungsvariablen: QFORMAT (nvfp4), CALIB_SIZE (512), KV_CACHE_QFORMAT (fp8_cast)
set -euo pipefail

MODE="${1:-run}"
IMAGE="kolibri-modelopt:0.48.0"
MODEL="Aleph-Alpha/Kolibri-1.1"
QFORMAT="${QFORMAT:-nvfp4}"
CALIB_SIZE="${CALIB_SIZE:-512}"
KV_CACHE_QFORMAT="${KV_CACHE_QFORMAT:-fp8_cast}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/output_models"
mkdir -p "${OUT_DIR}"

PROXY=http://host.docker.internal:3128
NOPROXY=localhost,127.0.0.1,.muc,.bmwgroup.net
PROXY_ENV=(-e HTTP_PROXY=$PROXY -e HTTPS_PROXY=$PROXY -e http_proxy=$PROXY -e https_proxy=$PROXY
           -e NO_PROXY=$NOPROXY -e no_proxy=$NOPROXY)

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "Baue Image ${IMAGE} ..."
  docker build --add-host=host.docker.internal:host-gateway \
    --build-arg HTTP_PROXY=$PROXY --build-arg HTTPS_PROXY=$PROXY \
    --build-arg http_proxy=$PROXY --build-arg https_proxy=$PROXY \
    --build-arg NO_PROXY=$NOPROXY --build-arg no_proxy=$NOPROXY \
    -t "${IMAGE}" "${SCRIPT_DIR}/image"
fi

TTY_FLAGS=()
[ -t 0 ] && TTY_FLAGS=(-it)

docker run --rm "${TTY_FLAGS[@]}" --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --add-host=host.docker.internal:host-gateway \
  -v "${OUT_DIR}:/workspace/output_models" \
  -v "${SCRIPT_DIR}/image/run_hf_ptq_gb10.py:/app/run_hf_ptq_gb10.py:ro" \
  -v "${SCRIPT_DIR}/image/fix_kolibri_export.py:/app/fix_kolibri_export.py:ro" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN="${HF_TOKEN:-}" "${PROXY_ENV[@]}" \
  -e MODE="${MODE}" -e MODEL="${MODEL}" -e QFORMAT="${QFORMAT}" \
  -e CALIB_SIZE="${CALIB_SIZE}" -e KV_CACHE_QFORMAT="${KV_CACHE_QFORMAT}" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  "${IMAGE}" bash -c '
set -euo pipefail
python3 - <<PY
import torch, transformers, modelopt
from transformers import AutoConfig, AutoModelForCausalLM
print("torch", torch.__version__, "| gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "| modelopt", modelopt.__version__)
cfg = AutoConfig.from_pretrained("$MODEL")
with torch.device("meta"):
    m = AutoModelForCausalLM.from_config(cfg)
print("model class:", type(m).__name__)
PY
[ "$MODE" = "check" ] && { echo "CHECK OK"; exit 0; }

SAVE_PATH="/workspace/output_models/Kolibri-1.1_${QFORMAT}_kv_${KV_CACHE_QFORMAT}"
python3 /app/run_hf_ptq_gb10.py \
  --pyt_ckpt_path="$MODEL" \
  --export_path="$SAVE_PATH" \
  --qformat="$QFORMAT" \
  --kv_cache_qformat="$KV_CACHE_QFORMAT" \
  --dataset=cnn_dailymail \
  --calib_size="$CALIB_SIZE" \
  --batch_size=1 \
  --inference_tensor_parallel=1 \
  --skip_generate
python3 /app/fix_kolibri_export.py "$SAVE_PATH"
chown -R "$HOST_UID:$HOST_GID" /workspace/output_models
chmod -R u+rwX,go+rX "$SAVE_PATH"
echo "Fertig. Checkpoint: $SAVE_PATH"
'
