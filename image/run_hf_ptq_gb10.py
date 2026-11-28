"""Run ModelOpt's examples/hf_ptq/hf_ptq.py with a GB10-friendly model loader.

On DGX Spark (GB10, unified memory) ``from_pretrained(device_map="cuda"/"auto")`` keeps a CPU
staging copy of every weight it has placed on the GPU until loading finishes, so a 72 GiB
FP8 model needs ~145 GiB during load and gets OOM-killed. Loading with ``device_map="cpu"``
does not have this overhead; afterwards we move the model to the GPU layer by layer.

Usage: python3 run_hf_ptq_gb10.py <hf_ptq.py args...>
"""

import ctypes
import gc
import runpy
import sys

import torch

sys.path.insert(0, ".")
import example_utils  # noqa: E402

_libc = ctypes.CDLL("libc.so.6")
_orig_from_pretrained_recording = example_utils._from_pretrained_recording


def _release_host_memory():
    gc.collect()
    _libc.malloc_trim(0)


def _move_to_gpu_layerwise(model, device="cuda"):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is not None:
        for i, layer in enumerate(layers):
            layer.to(device)
            if i % 4 == 0:
                _release_host_memory()
    model.to(device)
    _release_host_memory()


def _gb10_from_pretrained_recording(auto_class, ckpt_path, **kwargs):
    for key in ("max_memory", "offload_folder"):
        kwargs.pop(key, None)
    kwargs["device_map"] = "cpu"
    print("[gb10] Loading model on CPU (unified memory), then moving it to the GPU layer-wise ...")
    model = _orig_from_pretrained_recording(auto_class, ckpt_path, **kwargs)
    _release_host_memory()
    _move_to_gpu_layerwise(model)
    if hasattr(model, "hf_device_map"):
        model.hf_device_map = {"": torch.cuda.current_device()}
    print(
        f"[gb10] Model on GPU: {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated, "
        f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved"
    )
    return model


example_utils._from_pretrained_recording = _gb10_from_pretrained_recording

sys.argv = ["hf_ptq.py", *sys.argv[1:]]
runpy.run_path("hf_ptq.py", run_name="__main__")
