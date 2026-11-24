# gpt2_looped

`gpt2_base` with the middle layers looped. Same scripts, same checkpoint format;
`gpt2_base` is untouched and stays the baseline to compare against.

```
embed -> prelude blocks (once) -> core blocks (x loops) -> coda blocks (once) -> norm -> output
```

Extra loops are blended in as `x = x_in + gate * (core(x_in) - x_in)` with a learnable
per-channel `gate` that starts at 0. A trained `gpt2_base` checkpoint therefore loads
unchanged (`loop_gates` is in `Model.OPTIONAL_KEYS`) and the model starts out computing
exactly what it did before; training then decides how much to use the extra loops.

## First: check the install (needs torch + omegaconf, run from this folder)

    python check_looped.py

## Continue training a gpt2_base checkpoint with loops

    python train.py train.dataset_path=... tokenizer.path=tokenizer.json

Defaults in `configs/train/default.yaml` resume from `../gpt2_base/checkpoints/latest.pt` with
`reset_step` / `reset_optimizer` on, a new `seed`, and a fresh LR schedule. Watch the line
printed at every evaluation:

    val_loss by loops -> 1: ..., 2: ..., 3: ..., 4: ... | mean |gate| (loop 2..): ...

At step 0 all loop counts equal the base model's loss. Loops are worth keeping only if the
losses for 2-4 loops end up clearly below the 1-loop loss (and the gates move away from 0).

## Config keys (model: `configs/model/*.yaml`, train: `configs/train/default.yaml`)

| key | meaning |
|---|---|
| `prelude_blocks`, `coda_blocks` | blocks run once at start / end; core = the rest |
| `max_loops` | largest loop count (sets the size of `loop_gates`; fixed once training starts) |
| `loops` | default loop count for inference and the headline validation loss |
| `loop_choices` | loop counts sampled per optimizer step (with DDP all must be >= 2) |
| `bptt` | only the last N loops get gradients through the core |
| `gate_lr_mult` | LR multiplier for the gates |
| `eval_loops`, `eval_all_loops` | which loop count picks `best.pt`; also report all counts |

Chat with a chosen depth: `python chat.py --checkpoint ... --loops 3`.

TPU: every distinct loop count is a separate XLA graph (compiled once each), so the first
steps and first evaluations are slower.
