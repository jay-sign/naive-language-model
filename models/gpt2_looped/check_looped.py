"""Sanity checks for the looped model. Run from this folder:  python check_looped.py

1. A gpt2_base state dict loads (loop_gates are the only keys kept at fresh init).
2. With gates = 0, EVERY loop count reproduces the gpt2_base logits exactly.
3. With non-zero gates the KV-cache path matches the full forward pass.
4. bptt backward works and reaches the loop gates.
"""
import importlib.util
import os

import torch
from omegaconf import OmegaConf

here = os.path.dirname(os.path.abspath(__file__))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("base_model", os.path.join(here, "..", "gpt2_base", "model.py"))
looped = load_module("looped_model", os.path.join(here, "model.py"))

base_cfg = OmegaConf.create(dict(vocab_size=100, emb_dim=64, ffn_hidden_dim=128, context_window=32,
                                 num_blocks=6, num_heads=4, rope_theta=10000.0))
loop_cfg = OmegaConf.merge(base_cfg, dict(prelude_blocks=2, coda_blocks=2, max_loops=4, loops=3))

torch.manual_seed(0)
b = base.Model(base_cfg).eval()
m = looped.Model(loop_cfg).eval()

# 1. checkpoint compatibility (both raw and with wrapper prefixes)
fresh = m.load_weights({"_orig_mod." + k: v for k, v in b.state_dict().items()})
assert fresh == ["loop_gates"], fresh
print("1. gpt2_base weights load; fresh keys:", fresh)

# 2. gates = 0  ->  identical to the base model at every loop count
x = torch.randint(0, 100, (2, 16))
with torch.no_grad():
    ref = b(x)
    for n in range(1, 5):
        assert torch.allclose(m(x, loops=n), ref, atol=1e-5), f"loops={n} differs from base"
print("2. loops 1..4 all equal the base logits while gates are 0")

# 3. KV cache == full forward (non-zero gates so extra loops matter)
with torch.no_grad():
    m.loop_gates.normal_(0, 0.5)
    m.loops = 3
    assert not torch.allclose(m(x, loops=3), m(x, loops=1), atol=1e-3), "gates have no effect?"
    full = m(x, loops=3)
    last, cache = m.forward_cached(x)
    assert torch.allclose(last, full[:, -1], atol=1e-4), "prefill mismatch"
    _, cache = m.forward_cached(x[:, :-1])
    step, cache = m.forward_cached(x[:, -1:], cache=cache)
    assert torch.allclose(step, full[:, -1], atol=1e-4), "incremental mismatch"
    assert len(cache) == 2 + 3 * 2 + 2, len(cache)
print("3. KV-cache generation matches the full forward; cache slots =", len(cache))

# 4. truncated backprop
m.train()
m(x, loops=4, bptt=2).sum().backward()
assert m.loop_gates.grad is not None and m.loop_gates.grad.abs().sum() > 0
print("4. bptt backward OK; gate summary:", [round(g, 3) for g in m.gate_summary()])

# 5. optimizer groups cover every parameter exactly once
groups = m.optimizer_param_groups(10.0)
ids = [id(p) for g in groups for p in g["params"]]
assert len(ids) == len(set(ids)) == len(list(m.parameters()))
print("5. optimizer groups OK")
print("ALL CHECKS PASSED")
