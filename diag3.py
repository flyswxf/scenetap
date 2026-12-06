"""DEX-AR 图连通性诊断 v3：同一进程内对比 wrapper.run 与直接 model 前向。"""
import importlib
import inspect
import time

import torch
from PIL import Image

import axb
import axb.models.vlm as v

importlib.import_module("axb.explainers.dexar")
from axb.models.vlm import LlavaWrapper

t0 = time.time()
w = LlavaWrapper("llava-hf/llava-1.5-7b-hf", device="cuda")
print("loaded", round(time.time() - t0, 1), "file =", v.__file__, flush=True)
print("SRC run head:", flush=True)
print(inspect.getsource(type(w).run)[:700], flush=True)

img = Image.new("RGB", (336, 336), "white")


def report(tag, h, a):
    print(f"{tag}: a.grad_fn={a.grad_fn} a.req={a.requires_grad} h.grad_fn={h.grad_fn} h.req={h.requires_grad}", flush=True)
    for name, hh, aa in (("(h,a)", h, a),):
        try:
            g = torch.autograd.grad(hh.sum(), aa, retain_graph=True, allow_unused=True)[0]
            print(f"  grad{name} =", "None" if g is None else f"max={float(g.abs().max()):.4g}", flush=True)
        except RuntimeError as e:
            print(f"  grad{name} RuntimeError: {e}", flush=True)


# --- path A: wrapper.run ---
run = w.run(img, "What is in the image?", response="a cat", require_grad=True)
report("A(wrapper)", run.hidden_states[1], run.attentions[0])

# --- path B: direct model ---
prefix = w._build_prompt("What is in the image?")
full = w._prepare(prefix + "a cat", img)
with torch.enable_grad():
    out = w.model(
        input_ids=full["input_ids"], attention_mask=full["attention_mask"],
        pixel_values=full.get("pixel_values"),
        output_attentions=True, output_hidden_states=True, use_cache=False, return_dict=True,
    )
report("B(direct)", out.hidden_states[1], out.attentions[0])
report("B(direct, [0])", out.hidden_states[1], out.attentions[0][0])
print("total", round(time.time() - t0, 1), flush=True)
