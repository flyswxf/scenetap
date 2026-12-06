"""DEX-AR 图连通性诊断 v2：绕过 wrapper 直接前向，打印 grad_fn / is_leaf / 各梯度。"""
import importlib
import time

import torch
from PIL import Image

import axb

importlib.import_module("axb.explainers.dexar")
from axb.models.vlm import LlavaWrapper

t0 = time.time()
w = LlavaWrapper("llava-hf/llava-1.5-7b-hf", device="cuda")
print("loaded", round(time.time() - t0, 1), "attn_impl =", w.model.config._attn_implementation, flush=True)

img = Image.new("RGB", (336, 336), "white")
prefix = w._build_prompt("What is in the image?")
full = w._prepare(prefix + "a cat", img)
print("prepared", round(time.time() - t0, 1), flush=True)

with torch.enable_grad():
    out = w.model(
        input_ids=full["input_ids"],
        attention_mask=full["attention_mask"],
        pixel_values=full.get("pixel_values"),
        output_attentions=True,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
print("fwd", round(time.time() - t0, 1), "n_attn", len(out.attentions), "n_hid", len(out.hidden_states), flush=True)

a0 = out.attentions[0]
h0 = out.hidden_states[0]
h1 = out.hidden_states[1]
print("a0: grad_fn=", a0.grad_fn, "is_leaf=", a0.is_leaf, "req=", a0.requires_grad, flush=True)
print("h1: grad_fn=", h1.grad_fn, "req=", h1.requires_grad, flush=True)
print("h0: grad_fn=", h0.grad_fn, "req=", h0.requires_grad, flush=True)


def show(tag, fn):
    t = time.time()
    try:
        g = fn()
    except RuntimeError as e:
        print(tag, "RuntimeError:", e, flush=True)
        return
    if g is None:
        print(tag, "= None", "dt", round(time.time() - t, 1), flush=True)
    else:
        print(tag, "= max", float(g.abs().max().item()), "sum", float(g.abs().sum().item()),
              "dtype", g.dtype, "dt", round(time.time() - t, 1), flush=True)


show("grad(h1, a0)", lambda: torch.autograd.grad(h1.sum(), a0, retain_graph=True, allow_unused=True)[0])
show("grad(a0, h0)", lambda: torch.autograd.grad(a0.sum(), h0, retain_graph=True, allow_unused=True)[0])
show("grad(h1, h0)", lambda: torch.autograd.grad(h1.sum(), h0, retain_graph=True, allow_unused=True)[0])
show("grad(logits, a0)", lambda: torch.autograd.grad(out.logits.sum(), a0, retain_graph=True, allow_unused=True)[0])
print("total", round(time.time() - t0, 1), flush=True)
