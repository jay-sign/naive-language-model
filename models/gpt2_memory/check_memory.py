"""Sanity checks for the memory layer. Run from this folder:  python check_memory.py

 1. A gpt2_base state dict loads (only memory.* keys keep their fresh init).
 2. While the gate is 0 the logits equal gpt2_base exactly.
 3. The fast product-key search returns exactly the brute-force top-k over all slots.
 4. KV-cache generation matches the full forward pass (gate open).
 5. freeze_base(): only memory parameters train; gradients reach the value table, sparsely.
 6. Optimizer groups cover every trainable parameter exactly once.
 7. memory_report() runs.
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
mem_mod = load_module("memory_model", os.path.join(here, "model.py"))

base_cfg = OmegaConf.create(dict(vocab_size=100, emb_dim=64, ffn_hidden_dim=128, context_window=32,
                                 num_blocks=6, num_heads=4, rope_theta=10000.0))
mem_cfg = OmegaConf.merge(base_cfg, dict(memory_after_block=2, memory_sub_keys=16, memory_heads=4,
                                         memory_key_dim=32, memory_topk=4))

torch.manual_seed(0)
b = base.Model(base_cfg).eval()
m = mem_mod.Model(mem_cfg).eval()

# 1. checkpoint compatibility (also with wrapper prefixes)
fresh = m.load_weights({"_orig_mod." + k: v for k, v in b.state_dict().items()})
assert fresh and all(k.startswith("memory.") for k in fresh), fresh
print(f"1. gpt2_base weights load; {len(fresh)} memory.* keys keep their fresh init")

# 2. gate = 0 -> identical to the base model
x = torch.randint(0, 100, (2, 16))
with torch.no_grad():
    assert torch.allclose(m(x), b(x), atol=1e-5), "memory changes the output while the gate is 0"
print("2. logits equal gpt2_base while the gate is 0")

# 3. fast search == brute force over all n*n slots
mem = m.memory
with torch.no_grad():
    h = mem.norm(torch.randn(20, 64))
    idx, w = mem.select(h)
    q = mem.split_query(h)                                              # [N, H, 2, half]
    s = torch.einsum("nhcd,chkd->nhck", q, mem.keys.float())            # [N, H, 2, n]
    full = (s[:, :, 0, :, None] + s[:, :, 1, None, :]).flatten(-2)      # [N, H, n*n]; slot = a*n + b
    best, best_idx = full.topk(mem.topk, dim=-1)
    assert torch.equal(idx.sort(-1).values, best_idx.sort(-1).values), "search missed the true top-k"
    assert torch.allclose(w, torch.softmax(full.gather(-1, idx), -1), atol=1e-5), "weights do not match slot scores"
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
print(f"3. product-key search == brute force over {mem.num_slots} slots")

# 4. KV cache == full forward (open the gate so the memory matters)
with torch.no_grad():
    m.memory.gate.normal_(0, 0.5)
    assert not torch.allclose(m(x), b(x), atol=1e-3), "gate has no effect?"
    full_logits = m(x)
    last, cache = m.forward_cached(x)
    assert torch.allclose(last, full_logits[:, -1], atol=1e-4), "prefill mismatch"
    _, cache = m.forward_cached(x[:, :-1])
    step, cache = m.forward_cached(x[:, -1:], cache=cache)
    assert torch.allclose(step, full_logits[:, -1], atol=1e-4), "incremental mismatch"
print("4. KV-cache generation matches the full forward pass")

# 5. freezing + gradient flow
m.freeze_base()
trainable = {n for n, p in m.named_parameters() if p.requires_grad}
assert trainable and all(n.startswith("memory.") for n in trainable), trainable
m.train()
m.zero_grad()
m(x).sum().backward()
g = m.memory.values.weight.grad
assert g is not None and g.abs().sum() > 0, "no gradient reached the value table"
rows = int((g.abs().sum(-1) > 0).sum())
assert rows <= x.numel() * mem.heads * mem.topk
assert all(p.grad is None for n, p in m.named_parameters() if not n.startswith("memory."))
print(f"5. only memory.* trains; {rows}/{mem.num_slots} value rows got gradient from this batch")

# 6. optimizer groups
groups = m.optimizer_param_groups(value_lr_mult=5.0)
ids = [id(p) for gr in groups for p in gr["params"]]
assert len(ids) == len(set(ids)) == len([p for p in m.parameters() if p.requires_grad])
print("6. optimizer groups OK:", [(len(gr["params"]), gr["lr_mult"]) for gr in groups])

# 7. report
print("7.", m.memory_report(x).strip())
print("ALL CHECKS PASSED")
