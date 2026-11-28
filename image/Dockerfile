FROM nvcr.io/nvidia/vllm:26.02-py3
ARG MODELOPT_REF=0.48.0
# Kolibri 1.1 ist bisher nur in transformers main (noch in keinem Release).
ARG TRANSFORMERS_REF=bdc94eee07d5198917c6f1a6fbe7d9dfa49c272b
ENV PIP_ROOT_USER_ACTION=ignore
RUN git clone -q -c advice.detachedHead=false -b ${MODELOPT_REF} --depth 1 \
      https://github.com/NVIDIA/Model-Optimizer.git /app/Model-Optimizer \
 && python3 -c "import torch, triton; print(f'torch=={torch.__version__}\ntriton=={triton.__version__}')" > /tmp/constraints.txt \
 && pip install -q --no-cache-dir -c /tmp/constraints.txt -e "/app/Model-Optimizer[hf]" \
 && pip install -q --no-cache-dir -c /tmp/constraints.txt \
      "transformers @ git+https://github.com/huggingface/transformers@${TRANSFORMERS_REF}"
WORKDIR /app/Model-Optimizer/examples/hf_ptq
ENTRYPOINT []
