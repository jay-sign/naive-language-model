# gpt2_memory

`gpt2_base` plus a **product-key memory layer**: a big table of learned vectors
(102,400 slots by default) that every token reads through a fast key lookup.
`gpt2_base` is untouched and stays the baseline.

```
... block 0-7 -> [ memory: hidden -> query -> top-k slots -> weighted sum ] -> block 8-15 -> ...
```

How a token reads the memory (`ProductKeyMemory` in `model.py`):

1. RMSNorm the hidden state, project it to a query per head (8 heads), center queries across
   tokens with BatchNorm1d (prevents anisotropic collapse onto a few slots), split into two
   halves, and RMS-normalise each half.
2. Each half is compared with its own 320 L2-normalised sub-keys; the best 32 of each are
   combined and the best 32 pairs kept. A pair (a, b) is slot `a*320 + b`, so 102,400 slots
   are searched with 640 comparisons per head. The search is exact (checked against brute force).
3. Softmax over the 32 scores, weighted sum of the slot vectors (all heads summed), RMSNorm
   to restore value scale.
4. Multiply by SiLU(Linear(hidden)) (input-dependent gate), project, scale by a learned
   per-channel `gate` that **starts at 0**, add to the residual stream.

Because the gate starts at 0, a trained `gpt2_base` checkpoint loads unchanged (all `memory.*`
keys are in `OPTIONAL_KEYS`) and the model computes exactly what it did before. Training then
decides how much to use the memory.

## First: check the install (needs torch + omegaconf, run from this folder)

    python check_memory.py

## Train only the memory on top of a trained gpt2_base checkpoint

    python train.py train.dataset_path=... tokenizer.path=tokenizer.json

Defaults in `configs/train/default.yaml`: resume from `../gpt2_base/checkpoints/latest.pt`,
`freeze_base: true` (only `memory.*` trains), fresh optimizer and LR schedule, new seed.
Set `total_steps` for your token budget: tokens = total_steps x batch_size x chips x grad_accum x 512.

Each evaluation prints the usual validation loss plus a memory health line:

    memory -> slots used: 83.2% | evenly-used slots: 41.0% | mean |gate|: 0.1234

* `slots used` / `evenly-used slots` (on a fixed probe batch): if they stay tiny the memory has
  collapsed onto a few slots.
* `mean |gate|`: stays near 0 = the model ignores the memory.
* At step 0 the validation loss equals the base model's. The real test is whether it then drops
  below the base loss on held-out data (watch the train/validation gap too: a big memory can
  memorise the training text without helping on new text).

## Config keys

| key | where | meaning |
|---|---|---|
| `memory_after_block` | model | memory runs after this block (null = no memory = plain gpt2_base) |
| `memory_sub_keys` | model | slots = sub_keys squared (320 -> 102,400) |
| `memory_heads`, `memory_key_dim`, `memory_topk` | model | searches per token, query size per head, slots read per head |
| `freeze_base` | train | true = train only the memory layer. Set false for a joint fine-tune or for SFT |
| `memory_value_lr_mult` | train | LR multiplier for the value table |
| `memory_lr_mult` | train | LR multiplier for the other memory parts (keys, query, projections) |
| `memory_gate_lr_mult` | train | LR multiplier for `memory.gate` (starts at 0) |

Training memory: the value table has `slots x emb_dim` parameters (~105M for 100k slots, ~1B for
1M slots); gradients are dense, and AdamW keeps two more copies. The search itself allocates
about `batch_size x 512 x heads x topk^2` floats - lower `batch_size` if you run out of memory.

SFT: the train config is shared by the SFT scripts, so run them with `train.freeze_base=false`
unless you really want to freeze the base there.
