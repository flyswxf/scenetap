"""DEX-AR 图连通性诊断：定位 logit-lens 标量到注意力权重的梯度为何全零。"""
import importlib

import torch
from PIL import Image

import axb

importlib.import_module("axb.explainers.dexar")
from axb.models.vlm import LlavaWrapper

w = LlavaWrapper("llava-hf/llava-1.5-7b-hf", device="cuda")
print("model dtype =", w.dtype, "device =", w.device)

img = Image.new("RGB", (336, 336), "white")
run = w.run(img, "What is in the image?", response="a cat", require_grad=True)

print("n_layers(attn) =", len(run.attentions))
a0 = run.attentions[0]
print("attn0 shape =", tuple(a0.shape), "dtype =", a0.dtype, "requires_grad =", a0.requires_grad)
print("hidden len =", len(run.hidden_states), "h0 dtype =", run.hidden_states[0].dtype)

for l in (0, 7, 22, 31):
    h = run.hidden_states[l + 1]
    try:
        g = torch.autograd.grad(h.sum(), run.attentions[l], retain_graph=True, allow_unused=True)[0]
        desc = "None" if g is None else f"max={g.abs().max().item():.3e} sum={g.abs().sum().item():.3e} dtype={g.dtype}"
        print(f"[h{l+1} -> attn{l}] {desc}  (h.requires_grad={h.requires_grad})")
    except RuntimeError as e:
        print(f"[h{l+1} -> attn{l}] RuntimeError: {e}")

l = 22
h = run.hidden_states[l + 1]
z = w.lens_logits(h)
print("lens z dtype =", z.dtype, "requires_grad =", z.requires_grad)
try:
    g2 = torch.autograd.grad(z.sum(), run.attentions[l], retain_graph=True, allow_unused=True)[0]
    desc = "None" if g2 is None else f"max={g2.abs().max().item():.3e} sum={g2.abs().sum().item():.3e}"
    print(f"[lens_sum -> attn{l}] {desc}")
except RuntimeError as e:
    print(f"[lens_sum -> attn{l}] RuntimeError: {e}")

# 单个 dot: attn 与 h 的直接联系
row = torch.zeros_like(run.attentions[0])
print("done")
