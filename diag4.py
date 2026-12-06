"""诊断 v4：单次前向，验证「对 attn[0] 视图反传」可用的替代形式（尤其是 _base 回退）。

结论预期：select[0] 视图反传为 None，而 a[0]._base（真正参与前向的 (1,H,S,S)）反传正常。
"""
import importlib
import time

import torch
from PIL import Image

import axb

importlib.import_module("axb.explainers.dexar")
from axb.models.vlm import LlavaWrapper

t0 = time.time()
w = LlavaWrapper("llava-hf/llava-1.5-7b-hf", device="cuda")
print("loaded", round(time.time() - t0, 1), flush=True)

img = Image.new("RGB", (336, 336), "white")
prefix = w._build_prompt("What is in the image?")
full = w._prepare(prefix + "a cat", img)

with torch.enable_grad():
    out = w.model(
        input_ids=full["input_ids"], attention_mask=full["attention_mask"],
        pixel_values=full.get("pixel_values"), output_attentions=True,
        output_hidden_states=True, use_cache=False, return_dict=True,
    )

a = out.attentions[0]
h = out.hidden_states[1]
print("attn shape", tuple(a.shape), "hidden shape", tuple(h.shape), flush=True)
base = getattr(a[0], "_base", None)
print("a.grad_fn=", a.grad_fn, flush=True)
print("a[0].grad_fn=", a[0].grad_fn, "| _base is a:", base is a, flush=True)


def test(tag, xt):
    try:
        g = torch.autograd.grad(h.sum(), xt, retain_graph=True, allow_unused=True)[0]
        msg = "None" if g is None else f"max={float(g.abs().max()):.4g} shape={tuple(g.shape)}"
        print(f"{tag:16s} xt.grad_fn={xt.grad_fn} -> {msg}", flush=True)
    except RuntimeError as e:
        print(f"{tag:16s} RuntimeError: {e}", flush=True)


test("full4d", a)
test("select[0]", a[0])
test("select._base", a[0]._base)
test("squeeze0", a.squeeze(0))

# 重点：模拟 修复后 的路径 —— 对视图的 _base 反传，再取 [0] 还原 (H,S,S)
g = torch.autograd.grad(h.sum(), a[0]._base, retain_graph=True, allow_unused=True)[0]
if g is not None:
    row = g[0][:, 0, :]  # (H, S)
    print("FIX-PATH ok: grad[0] shape", tuple(g[0].shape), "max", float(g[0].abs().max()), flush=True)
else:
    print("FIX-PATH failed: grad is None", flush=True)
print("done", round(time.time() - t0, 1), flush=True)
