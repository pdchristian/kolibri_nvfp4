"""Compare a Kolibri-1.1 NVFP4 export against the FP8 source checkpoint (key coverage + numerics)."""
import glob, json, random, sys
import torch
from safetensors import safe_open

src = glob.glob("/hf/hub/models--Aleph-Alpha--Kolibri-1.1/snapshots/*/")[0]
out = sys.argv[1]
smap = json.load(open(src + "model.safetensors.index.json"))["weight_map"]
omap = json.load(open(out + "/model.safetensors.index.json"))["weight_map"]

src_w = {k for k in smap if not k.endswith("weight_scale_inv")}
missing = sorted(k for k in src_w if k not in omap)
extra = sorted(k for k in omap if k not in src_w and not k.endswith(("weight_scale", "weight_scale_2", "input_scale")))
print(f"source tensors (w/o FP8 scales): {len(src_w)} | missing in export: {len(missing)} | unexpected in export: {len(extra)}")
print("  missing e.g.", missing[:3], "| unexpected e.g.", extra[:3])

def get(m, base, k):
    with safe_open(base + "/" + m[k], "pt") as f: return f.get_tensor(k)

def src_weight(k):
    w = get(smap, src, k)
    if k + "_scale_inv" in smap:
        s = get(smap, src, k + "_scale_inv").float()
        s = s.repeat_interleave(128, 0).repeat_interleave(128, 1)[: w.shape[0], : w.shape[1]]
        return w.float() * s
    return w.float()

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
def nvfp4_weight(k):
    if k + "_scale" not in omap:
        return get(omap, out, k).float()
    p = get(omap, out, k)  # uint8, two values per byte
    lo, hi = E2M1[(p & 0xF).long()], E2M1[(p >> 4).long()]
    q = torch.stack([lo, hi], -1).reshape(p.shape[0], -1)
    s = get(omap, out, k + "_scale").float().repeat_interleave(16, 1)
    return q * s * get(omap, out, k + "_scale_2").float()

random.seed(0)
pats = ["mlp.experts.{e}.gate_proj", "mlp.experts.{e}.up_proj", "mlp.experts.{e}.down_proj",
        "mlp.shared_experts.down_proj", "self_attn.q_proj", "self_attn.o_proj"]
worst = 1.0
for layer in [0, 2, 9, 17, 33, 49]:
    for pat in (["mlp.gate_proj", "mlp.down_proj", "self_attn.q_proj"] if layer < 2 else pats):
        k = f"model.layers.{layer}.{pat.format(e=random.randrange(384))}.weight"
        a, b = src_weight(k), nvfp4_weight(k)
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()
        rel = ((a - b).norm() / a.norm()).item()
        worst = min(worst, cos)
        print(f"  {k:55s} shape={tuple(a.shape)} cos={cos:.4f} rel_err={rel:.3f}")
print(f"worst cosine similarity: {worst:.4f}")
inp = [get(omap, out, k).item() for k in random.sample([k for k in omap if k.endswith("input_scale")], 2000)]
print(f"input_scale over 2000 samples: min={min(inp):.3e} max={max(inp):.3e} zeros={sum(v == 0 for v in inp)}")
