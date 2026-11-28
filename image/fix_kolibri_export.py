"""Post-process a ModelOpt NVFP4 export of Aleph-Alpha/Kolibri-1.1.

ModelOpt 0.48.0 cannot reverse Transformers' fused-expert conversion for FP8 source checkpoints
("expert converter arity mismatch"). As a consequence the export
  * carries the obsolete FP8 ``experts.*.weight_scale_inv`` tensors over from the source,
  * lists every expert projection in ``ignore`` / ``exclude_modules`` (i.e. "not quantized"),
    although they contain NVFP4 weights,
  * keeps Transformers' internal names instead of the original checkpoint names.

In addition, the aleph-alpha-inference vLLM plugin computes the query of shared-KV layers
(``kv_source_layers[i] != i``) with a query-only projection that supports only BF16 or block-FP8
weights. Their ``q_proj`` is therefore restored from the (BF16) source checkpoint and excluded
from quantization.

This script fixes all of the above in place. It is idempotent.

Usage: python3 fix_kolibri_export.py <export_dir> [<source_checkpoint_dir>]
"""

import json
import os
import re
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SOURCE_REPO = "Aleph-Alpha/Kolibri-1.1"
# Inverse of transformers' conversion_mapping["kolibri1"] renamings.
RENAMES = [
    ("mlp.gate.e_score_correction_bias", "moe.router.expert_bias"),
    ("post_self_attn_layernorm", "post_attn_norm"),
    ("post_mlp_layernorm", "post_ffn_norm"),
]
STALE_KEY = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight_scale_inv$")
EXPERT_MODULE = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj$")
QUANT_SUFFIXES = (".weight_scale", ".weight_scale_2", ".input_scale")


def rename(key: str) -> str:
    for old, new in RENAMES:
        key = key.replace(old, new)
    return key


def shared_kv_layers(export_dir: Path) -> list[int]:
    config = json.loads((export_dir / "config.json").read_text())
    return [i for i, src in enumerate(config.get("kv_source_layers") or []) if src != i]


def source_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(SOURCE_REPO, local_files_only=True))


def bf16_query_weights(export_dir: Path, src: Path, layers: list[int], index: dict) -> dict:
    """Source BF16 ``q_proj`` weights of the shared-KV layers that are still quantized."""
    keys = [
        f"model.layers.{i}.self_attn.q_proj.weight"
        for i in layers
        if f"model.layers.{i}.self_attn.q_proj.weight_scale" in index["weight_map"]
    ]
    if not keys:
        return {}
    src_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for key in keys:
        with safe_open(str(src / src_map[key]), framework="pt") as f:
            out[key] = f.get_tensor(key)
        assert out[key].dtype.is_floating_point and out[key].element_size() == 2, key
    return out


def fix_shards(export_dir: Path, replace: dict) -> None:
    index_path = export_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    drop = {k.removesuffix(".weight") + s for k in replace for s in QUANT_SUFFIXES}
    new_map = {}
    dropped = renamed = replaced = 0
    for shard in sorted(set(index["weight_map"].values())):
        path = export_dir / shard
        tensors, changed = {}, False
        with safe_open(str(path), framework="pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                if STALE_KEY.search(key) or key in drop:
                    dropped += 1
                    changed = True
                    continue
                new_key = rename(key)
                if new_key != key:
                    renamed += 1
                    changed = True
                if new_key in replace:
                    tensors[new_key] = replace[new_key]
                    replaced += 1
                    changed = True
                else:
                    tensors[new_key] = f.get_tensor(key)
                new_map[new_key] = shard
        if changed:
            tmp = path.with_suffix(".tmp")
            save_file(tensors, str(tmp), metadata=metadata)
            os.replace(tmp, path)
            print(f"  rewrote {shard}")
        del tensors
    index["weight_map"] = dict(sorted(new_map.items()))
    index_path.write_text(json.dumps(index, indent=2))
    print(
        f"shards: dropped {dropped} tensors, renamed {renamed}, "
        f"restored {replaced} BF16 shared-KV q_proj weights"
    )


def fix_exclude_list(modules: list[str], extra: list[str]) -> list[str]:
    fixed = [rename(m) for m in modules if not EXPERT_MODULE.search(m)]
    return fixed + [m for m in extra if m not in fixed]


def fix_configs(export_dir: Path, layers: list[int]) -> None:
    extra = [f"model.layers.{i}.self_attn.{p}_proj" for i in layers for p in ("q", "k", "v")]

    hf_quant_path = export_dir / "hf_quant_config.json"
    hf_quant = json.loads(hf_quant_path.read_text())
    q = hf_quant["quantization"]
    before = len(q.get("exclude_modules", []))
    q["exclude_modules"] = fix_exclude_list(q.get("exclude_modules", []), extra)
    hf_quant_path.write_text(json.dumps(hf_quant, indent=4))

    config_path = export_dir / "config.json"
    config = json.loads(config_path.read_text())
    qc = config["quantization_config"]
    qc["ignore"] = fix_exclude_list(qc.get("ignore", []), extra)
    config_path.write_text(json.dumps(config, indent=2))
    print(f"configs: exclude_modules {before} -> {len(q['exclude_modules'])}")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    layers = shared_kv_layers(out)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    replace = bf16_query_weights(out, source_dir(sys.argv[2] if len(sys.argv) > 2 else None), layers, index)
    print(f"shared-KV layers: {layers}")
    fix_shards(out, replace)
    fix_configs(out, layers)
