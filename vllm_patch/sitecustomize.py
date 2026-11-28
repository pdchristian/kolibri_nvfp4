"""Run the aleph-alpha-inference Kolibri 1.1 plugin on DGX Spark (GB10, SM121).

Loaded automatically by Python because this directory is on PYTHONPATH (inherited by every
spawned vLLM process). The plugin targets SM100/SM90 and relies on FlashAttention-4 there;
FA4's SM120 forward has no paged-KV support. On SM12x this hook therefore patches the plugin,
right after its modules are imported, to use only kernels that run on SM12x:

* model.vllm_model: skip the SM100/SM90-only GPU check (off datacenter Blackwell the
  plugin's sparse routing/attention kernels are portable mma.sync kernels).
* model.vllm_config: serve the sliding-window layers with vLLM's FlashAttention-2 instead of
  FA4, and disable SWA bounded replay (its replay attention calls FA4 directly).
* kernels.vllm_backend: disable prefill staging, whose union-tile attention calls FA4 with
  paged KV; sparse prefill then uses the direct NVFP4 attention kernel.

On any other GPU the plugin runs unchanged.
"""

import importlib.abc
import importlib.machinery
import sys


def _is_sm12x():
    from vllm.platforms import current_platform

    capability = current_platform.get_device_capability()
    return capability is not None and capability.major == 12


def _patch_model(module):
    original = module._require_supported_gpu

    def _require_supported_gpu():
        if not _is_sm12x():
            original()

    module._require_supported_gpu = _require_supported_gpu


def _patch_config(module):
    cls = module.Kolibri1SparseConfig
    original = cls.verify_and_update_config

    def verify_and_update_config(config):
        if not _is_sm12x():
            return original(config)
        config.cache_config.swa_bounded_replay = False
        original(config)
        config.attention_config.flash_attn_version = 2
        module.logger.info("Kolibri on SM12x: SWA layers on FlashAttention-2, no bounded replay")

    cls.verify_and_update_config = staticmethod(verify_and_update_config)


def _patch_backend(module):
    cls = module.Block8Impl
    original = cls.__init__

    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if _is_sm12x():
            self._allow_prefill_staging = False

    cls.__init__ = __init__


_PATCHES = {
    "aleph_alpha_inference.model.vllm_model": _patch_model,
    "aleph_alpha_inference.model.vllm_config": _patch_config,
    "aleph_alpha_inference.kernels.vllm_backend": _patch_backend,
}


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        patch = _PATCHES.get(fullname)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = _PatchLoader(spec.loader, patch)
        return spec


sys.meta_path.insert(0, _Finder())
