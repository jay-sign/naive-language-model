import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RotaryEmbedding(nn.Module):
    """Apply rotary position embeddings to query and key head vectors."""

    def __init__(self, head_dim, theta=10_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension.")
        if theta <= 0:
            raise ValueError("rope_theta must be > 0.")

        frequencies = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (frequencies / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((-odd, even), dim=-1).flatten(-2)

    def forward(self, q, k, position_offset=0):
        sequence_length = q.shape[-2]
        positions = torch.arange(
            position_offset,
            position_offset + sequence_length,
            device=q.device,
            dtype=self.inv_freq.dtype,
        )
        angles = torch.outer(positions, self.inv_freq)
        cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype=q.dtype)
        sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype=q.dtype)

        # Broadcast [T, D] position factors over [B, H, T, D].
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        assert config.emb_dim % config.num_heads == 0

        self.num_heads = config.num_heads
        self.head_dim = config.emb_dim // config.num_heads
        self.rope = RotaryEmbedding(self.head_dim, theta=config.rope_theta)

        # Compute Q, K and V in one matrix multiplication.
        self.qkv = nn.Linear(config.emb_dim, 3 * config.emb_dim, bias=False)

        # Mix information from all heads.
        self.proj = nn.Linear(config.emb_dim, config.emb_dim, bias=False)
        self.proj._residual = True

    def forward(self, x, cache=None, position_offset=0):
        B, T, C = x.shape

        # (B, T, C) -> (B, T, 3C)
        qkv = self.qkv(x)

        # (B, T, 3C)
        # -> (B, T, 3, H, D)
        qkv = qkv.view(B, T, 3, self.num_heads, self.head_dim)

        # (B, T, 3, H, D)
        # -> (3, B, H, T, D)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        Q, K, V = qkv.unbind(0)
        Q, K = self.rope(Q, K, position_offset=position_offset)

        if cache is not None:
            cached_K, cached_V = cache

            # Append the new K/V to the existing cache.
            K = torch.cat([cached_K, K], dim=2)
            V = torch.cat([cached_V, V], dim=2)

            # During cached generation, Q contains only the new
            # token(s), so there are no future tokens to mask.
            is_causal = False

        else:
            # Normal training / first prompt pass.
            is_causal = True

        # Optimized scaled dot-product attention.
        out = nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)

        # (B, H, T, D) -> (B, T, H, D)
        out = out.transpose(1, 2)

        # (B, T, H, D) -> (B, T, C)
        out = out.contiguous().view(B, T, C)

        out = self.proj(out)

        # The updated cache contains every K/V seen so far.
        new_cache = (K, V)

        return out, new_cache

class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 3 projections, no biases needed
        self.gate = nn.Linear(config.emb_dim, config.ffn_hidden_dim, bias=False)  # W_gate
        self.up  = nn.Linear(config.emb_dim, config.ffn_hidden_dim, bias=False)  # W_up
        self.down = nn.Linear(config.ffn_hidden_dim, config.emb_dim, bias=False)  # W_down
        self.down._residual = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.silu(gate) * up creates the gated feature map
        gated = nn.functional.silu(self.gate(x)) * self.up(x)
        # Project back down to model dimension
        return self.down(gated)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.attn_norm = nn.RMSNorm(self.config.emb_dim, eps=1e-6)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = nn.RMSNorm(self.config.emb_dim, eps=1e-6)
        self.ffn = SwiGLU(config)

    def forward(self, x, cache=None, position_offset=0):
        # Attention
        attn_out, new_cache = self.attn(
            self.attn_norm(x),
            cache=cache,
            position_offset=position_offset,
        )
        x = x + attn_out

        # Feed-forward network
        x = x + self.ffn(self.ffn_norm(x))

        return x, new_cache


class ProductKeyMemory(nn.Module):
    """A big table of learned vectors that each token reads through a fast key lookup.

    Product keys: every slot is a pair (a, b) of two sub-keys, so `sub_keys`**2 slots
    (320 -> 102,400) are searched with only 2 * sub_keys comparisons per head.

      hidden -> RMSNorm -> query -> BatchNorm1d (centers across tokens) -> split & RMSNorm
             -> best `topk` slots per head (exact top-k over L2-normalized product keys)
             -> softmax over their scores -> weighted sum of slot vectors -> RMSNorm
             -> x SiLU(Linear(hidden))   (input-dependent gate)
             -> output projection -> x learned per-channel `gate` (starts at 0)

    Because `gate` starts at 0 the layer adds exactly nothing at first, so a trained
    model that gets this layer inserted still computes what it did before.
    """

    def __init__(self, emb_dim, sub_keys=320, heads=8, key_dim=128, topk=32):
        super().__init__()
        if key_dim % 2:
            raise ValueError("memory_key_dim must be even (it is split into two halves).")
        if topk > sub_keys:
            raise ValueError("memory_topk cannot exceed memory_sub_keys.")
        self.sub_keys, self.heads, self.half, self.topk = sub_keys, heads, key_dim // 2, topk
        self.num_slots = sub_keys * sub_keys

        self.norm = nn.RMSNorm(emb_dim, eps=1e-6)
        self.query = nn.Linear(emb_dim, heads * key_dim, bias=False)
        # Center queries across tokens so anisotropic transformer hidden states don't
        # collapse onto a tiny fraction of slots (Lample et al. 2019; PEER 2024).
        self.query_bn = nn.BatchNorm1d(heads * key_dim, affine=False)
        self.query_norm = nn.RMSNorm(self.half, eps=1e-6)   # keeps score scale (and slot usage) stable
        # Sub-keys: [which half, head, sub_key, half_dim]. Normalized in select() to prevent
        # winner-take-all norm inflation while keeping unit score variance at init.
        self.keys = nn.Parameter(torch.randn(2, heads, sub_keys, self.half) / math.sqrt(self.half))
        self.values = nn.Embedding(self.num_slots, emb_dim)
        self.val_norm = nn.RMSNorm(emb_dim, eps=1e-6)       # restore value scale before gating
        self.gate_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        # Zero => no effect at first. out_proj stays non-zero, so the gate still gets a gradient.
        self.gate = nn.Parameter(torch.zeros(emb_dim))
        self.reset_parameters()

    def reset_parameters(self):
        """Scale-invariant PKM initialisation (Lample et al. 2019; UltraMem 2024)."""
        std = 1.0 / math.sqrt(self.norm.normalized_shape[0])
        nn.init.normal_(self.query.weight, mean=0.0, std=std)
        nn.init.normal_(self.values.weight, mean=0.0, std=std)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=std)

    def split_query(self, h):
        """h: normalised hidden [N, D] -> centered, normalised queries [N, heads, 2, half] (float32)."""
        q = self.query_bn(self.query(h).float()).view(-1, self.heads, 2, self.half)
        return self.query_norm(q)

    def select(self, h):
        """h: normalised hidden [N, D] -> (slot ids [N, heads, topk], weights [N, heads, topk])."""
        k, n = self.topk, self.sub_keys
        q = self.split_query(h)
        keys = F.normalize(self.keys.float(), dim=-1)                       # [2, H, n, half]
        scores = torch.einsum("nhcd,chkd->nhck", q, keys)                   # [N, H, 2, n]
        top_s, top_i = scores.topk(k, dim=-1)                               # [N, H, 2, k]
        # Best k pairs among the k x k combinations (exact: the global top-k of the
        # full n x n grid always lies inside the per-half top-k).
        pair = top_s[:, :, 0, :, None] + top_s[:, :, 1, None, :]            # [N, H, k, k]
        best, flat = pair.flatten(-2).topk(k, dim=-1)                       # [N, H, k]
        ia = top_i[:, :, 0].gather(-1, flat // k)
        ib = top_i[:, :, 1].gather(-1, flat % k)
        return ia * n + ib, torch.softmax(best, dim=-1)

    def forward(self, x):
        """x: hidden [B, T, D] -> memory output to ADD to the residual stream [B, T, D]."""
        B, T, D = x.shape
        h = self.norm(x).reshape(B * T, D)
        idx, w = self.select(h)
        out = F.embedding_bag(
            idx.reshape(B * T, -1), self.values.weight,
            per_sample_weights=w.reshape(B * T, -1).to(self.values.weight.dtype), mode="sum",
        )
        out = self.val_norm(out).float() * F.silu(self.gate_proj(h).float())
        out = self.out_proj(out.to(x.dtype))
        return (self.gate * out).view(B, T, D)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()

        if config.vocab_size is None:
            raise ValueError(
                "vocab_size is missing. Set it from the tokenizer before creating the model."
            )

        self.config = config

        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.emb_dim)

        self.blocks = nn.ModuleList([Block(self.config) for i in range(self.config.num_blocks)])

        # Optional memory layer, applied right after block `memory_after_block`
        # (None = no memory: the model is exactly gpt2_base).
        self.memory_after = getattr(config, "memory_after_block", None)
        self.memory = None
        if self.memory_after is not None:
            if not 0 <= self.memory_after < config.num_blocks:
                raise ValueError(f"memory_after_block must be in [0, {config.num_blocks - 1}].")
            self.memory = ProductKeyMemory(
                emb_dim=config.emb_dim,
                sub_keys=int(getattr(config, "memory_sub_keys", 320)),
                heads=int(getattr(config, "memory_heads", 8)),
                key_dim=int(getattr(config, "memory_key_dim", 128)),
                topk=int(getattr(config, "memory_topk", 32)),
            )

        self.norm = nn.RMSNorm(self.config.emb_dim, eps=1e-6)

        self.out = nn.Linear(self.config.emb_dim, self.config.vocab_size, bias=False)

        # Weight sharing between token embedding and output projection.
        self.tok_emb.weight = self.out.weight

        self.apply(self._init_weights)
        if self.memory is not None:
            self.memory.reset_parameters()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Layers that project back into the residual stream get a
            # smaller std so the residual variance stays controlled.
            std = 0.02
            if getattr(module, "_residual", False):
                std /= math.sqrt(2 * self.config.num_blocks)

            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, x):
        """Training / evaluation forward: token ids [B, T] -> logits [B, T, V]."""
        B, T = x.shape

        if T > self.config.context_window:
            raise ValueError(
                f"Sequence length {T} exceeds context window "
                f"{self.config.context_window}."
            )

        x = self.tok_emb(x)

        # Transformer blocks.
        for i, block in enumerate(self.blocks):
            x, _ = block(x)
            if self.memory is not None and i == self.memory_after:
                x = x + self.memory(x)

        x = self.norm(x)

        # Vocabulary logits.
        return self.out(x)

    def forward_cached(self, x, cache=None):
        """Inference forward with a KV cache.

        x:     new token ids [B, T] (the whole prompt, or one new token).
        cache: per-block (K, V) from a previous call, or None to start fresh.

        Returns the logits of the LAST position only, shape [B, V] (only that
        one is ever sampled, so the vocabulary projection of the rest of the
        prompt is skipped), plus the updated cache.
        """
        B, T = x.shape

        # Number of tokens already stored in the cache.
        if cache is None:
            position_offset = 0
        else:
            position_offset = cache[0][0].shape[2]

        # RoPE can represent arbitrary positions, but the trained model still
        # has a fixed context budget for attention and KV-cache memory.
        sequence_length = position_offset + T
        if sequence_length > self.config.context_window:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds context window "
                f"{self.config.context_window}."
            )

        x = self.tok_emb(x)

        # Transformer blocks.
        new_cache = []
        for block_idx, block in enumerate(self.blocks):
            block_cache = None

            if cache is not None:
                block_cache = cache[block_idx]

            x, updated_cache = block(
                x,
                cache=block_cache,
                position_offset=position_offset,
            )

            new_cache.append(updated_cache)

            # The memory looks at one token at a time, so it needs no cache.
            if self.memory is not None and block_idx == self.memory_after:
                x = x + self.memory(x)

        x = self.norm(x)

        # Vocabulary logits for the last position.
        return self.out(x[:, -1]), new_cache

    @staticmethod
    def _sample(logits, temperature, top_k):
        """Pick the next token id from logits of shape [B, V]. Returns [B, 1]."""
        # Temperature 0 means greedy decoding.
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)

        # Temperature
        logits = logits / temperature

        # Top-K (cannot be larger than the vocabulary)
        logits, top_k_indices = torch.topk(logits, k=min(top_k, logits.shape[-1]), dim=-1)

        # Convert logits into probabilities
        probs = torch.softmax(logits, dim=-1)

        # Sample an index inside the Top-K list
        sampled_idx = torch.multinomial(probs, num_samples=1)

        # Convert Top-K index -> actual vocabulary ID
        return top_k_indices.gather(dim=-1, index=sampled_idx)

    def generate(self, text: str, tokenizer, max_output_tokens=512, temperature=0.8, top_k=40, stream=False, eos_token="<|endoftext|>"):
        device = self.tok_emb.weight.device
        context = self.config.context_window

        tokens = torch.tensor([tokenizer.encode(text).ids], dtype=torch.long, device=device)

        # When the window is full, only the most recent `keep` tokens are
        # re-fed to the model (this is what lets us generate past the context window).
        keep = context * 3 // 4

        # Special token used to stop generation (None if the tokenizer lacks it).
        eos_token_id = tokenizer.token_to_id(eos_token) if eos_token else None

        if stream:
            print(text, end="", flush=True)

        new_ids = []
        printed = 0

        with torch.inference_mode():
            # Prefill (a longer prompt only keeps its most recent tokens in the window).
            logits, cache = self.forward_cached(tokens[:, -context:])

            for _ in range(max_output_tokens):
                new_token = self._sample(logits, temperature, top_k)

                if new_token.item() == eos_token_id:
                    break

                # Adding to output
                tokens = torch.cat([tokens, new_token], dim=-1)
                new_ids.append(new_token.item())

                if stream:
                    # Decode everything generated so far and print only the new part.
                    # Wait while the text ends in a half-finished UTF-8 character.
                    new_text = tokenizer.decode(new_ids, skip_special_tokens=False)
                    if not new_text.endswith("�"):
                        print(new_text[printed:], end="", flush=True)
                        printed = len(new_text)

                # The last token is never fed back, so skip the useless forward pass.
                if len(new_ids) == max_output_tokens:
                    break

                if cache[0][0].shape[2] >= context:
                    # Window is full: rebuild the cache from the most recent tokens
                    # (the new token is already part of them).
                    logits, cache = self.forward_cached(tokens[:, -keep:])
                else:
                    # Generating new token
                    logits, cache = self.forward_cached(new_token, cache=cache)

        if stream:
            print(tokenizer.decode(new_ids, skip_special_tokens=False)[printed:], end="", flush=True)

        return tokenizer.decode(tokens[0].tolist(), skip_special_tokens=False)

    # ------------------------------------------------------------------
    # Loading weights. load_state_dict is left as plain PyTorch; every script
    # (trainers, chat, demo) calls load_weights instead, so changing how
    # weights are loaded is a one-place edit.
    # ------------------------------------------------------------------

    # State-dict keys that may be absent from an older checkpoint and are then left
    # at their fresh initialisation: here, every key of the memory layer (a gpt2_base
    # checkpoint has none of them). Empty when the model has no memory.
    @property
    def OPTIONAL_KEYS(self):
        if self.memory is None:
            return ()
        return tuple(f"memory.{name}" for name in self.memory.state_dict())

    @staticmethod
    def clean_state_dict(state_dict):
        """Strip wrapper prefixes: '_orig_mod.' (torch.compile) and 'module.' (DDP)."""
        prefixes = ("module.", "_orig_mod.")
        cleaned = {}
        for key, value in state_dict.items():
            while key.startswith(prefixes):  # wrappers can nest
                key = key.removeprefix("module.").removeprefix("_orig_mod.")
            cleaned[key] = value
        return cleaned

    def load_weights(self, state_dict):
        """Load a state dict (wrapper prefixes allowed) into this model.

        Raises RuntimeError on missing / unexpected keys (except OPTIONAL_KEYS)
        and on shape mismatches. Returns the list of OPTIONAL_KEYS that were
        absent and keep their fresh initialisation, so callers can log them.
        """
        result = self.load_state_dict(self.clean_state_dict(state_dict), strict=False)

        missing = [k for k in result.missing_keys if k not in self.OPTIONAL_KEYS]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                "Checkpoint does not match the model.\n"
                f"  missing keys:    {missing}\n"
                f"  unexpected keys: {list(result.unexpected_keys)}"
            )
        return [k for k in result.missing_keys if k in self.OPTIONAL_KEYS]

    def load(self, weight_path):
        """Load model weights from a checkpoint file into this model."""
        checkpoint = torch.load(weight_path, weights_only=True, map_location=self.tok_emb.weight.device)
        fresh = self.load_weights(checkpoint["model"])
        print("Model loaded!" + (f" (kept fresh init for: {fresh})" if fresh else ""))

    def save_checkpoint(self, path, extra_state=None, config=None):
        """Save a clean, portable checkpoint atomically to disk.

        The saved checkpoint dictionary contains:
          - 'model': cleaned state dict (stripped of module. / _orig_mod. wrapper prefixes)
          - 'config': model configuration (or custom full config if provided)
          - any additional key-value pairs passed via extra_state (e.g. optimizer, global_step).
        """
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        if config is None:
            cfg = self.config
            if hasattr(cfg, "_content") or type(cfg).__name__ == "DictConfig":
                try:
                    from omegaconf import OmegaConf
                    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
                except ImportError:
                    cfg_dict = dict(cfg)
            elif isinstance(cfg, dict):
                cfg_dict = cfg
            elif hasattr(cfg, "__dict__"):
                cfg_dict = vars(cfg)
            else:
                cfg_dict = cfg
            saved_config = {"model": cfg_dict}
        else:
            if hasattr(config, "_content") or type(config).__name__ == "DictConfig":
                try:
                    from omegaconf import OmegaConf
                    saved_config = OmegaConf.to_container(config, resolve=True)
                except ImportError:
                    saved_config = dict(config)
            else:
                saved_config = config

        checkpoint = {
            "model": self.clean_state_dict(self.state_dict()),
            "config": saved_config,
        }

        if extra_state:
            checkpoint.update(extra_state)

        tmp_path = path + ".tmp"
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)

    def save(self, path):
        """Save model weights and config to a checkpoint file."""
        self.save_checkpoint(path)

    @classmethod
    def from_checkpoint(cls, weight_path, vocab_size=None, device="cpu"):
        """Build a model from the config stored in a checkpoint and load its weights.

        vocab_size overrides the stored one (e.g. to take it from the tokenizer);
        if neither is available it is read from the embedding matrix.
        """
        try:
            from omegaconf import OmegaConf
            has_omegaconf = True
        except ImportError:
            has_omegaconf = False

        checkpoint = torch.load(weight_path, weights_only=True, map_location=device)
        raw_cfg = checkpoint["config"]["model"]
        if has_omegaconf:
            config = OmegaConf.create(raw_cfg)
        else:
            from types import SimpleNamespace
            config = SimpleNamespace(**raw_cfg) if isinstance(raw_cfg, dict) else raw_cfg

        if vocab_size is not None:
            config.vocab_size = vocab_size
        elif getattr(config, "vocab_size", None) is None:
            state_dict = checkpoint["model"]
            emb_shape = None
            for k, v in state_dict.items():
                if k.endswith("tok_emb.weight"):
                    emb_shape = v.shape[0]
                    break
            if emb_shape is None:
                emb_shape = cls.clean_state_dict(state_dict)["tok_emb.weight"].shape[0]
            config.vocab_size = emb_shape

        model = cls(config).to(device)
        model.load_weights(checkpoint["model"])
        return model

    # ------------------------------------------------------------------
    # Helpers used by the trainers
    # ------------------------------------------------------------------

    def freeze_base(self):
        """Freeze every weight except the memory layer's."""
        if self.memory is None:
            raise ValueError("freeze_base() needs a memory layer (set memory_after_block).")
        for name, p in self.named_parameters():
            p.requires_grad_(name.startswith("memory."))

    def optimizer_param_groups(self, value_lr_mult=1.0, memory_lr_mult=1.0, gate_lr_mult=1.0):
        """Optimizer groups over the TRAINABLE parameters only. Trainers multiply the
        scheduled LR by group['lr_mult'].  Memory parameters get no weight decay."""
        base, values, gate, memory = [], [], [], []
        for name, p in self.named_parameters():       # tied weights appear once
            if not p.requires_grad:
                continue
            if name == "memory.values.weight":
                values.append(p)
            elif name == "memory.gate":
                gate.append(p)
            elif name.startswith("memory."):
                memory.append(p)
            else:
                base.append(p)
        groups = []
        if base:
            groups.append({"params": base, "lr_mult": 1.0})
        if memory:
            groups.append({"params": memory, "lr_mult": float(memory_lr_mult), "weight_decay": 0.0})
        if values:
            groups.append({"params": values, "lr_mult": float(value_lr_mult), "weight_decay": 0.0})
        if gate:
            groups.append({"params": gate, "lr_mult": float(gate_lr_mult), "weight_decay": 0.0})
        return groups

    @torch.no_grad()
    def memory_report(self, x):
        """One-line health report of the memory on a probe batch x [B, T] of token ids:
        how many slots are picked at all, how evenly, and how open the gate is."""
        if self.memory is None:
            return ""
        was_training = self.training
        self.eval()
        h = self.tok_emb(x)
        for i in range(self.memory_after + 1):
            h, _ = self.blocks[i](h)
        mem = self.memory
        idx, _ = mem.select(mem.norm(h).reshape(-1, h.shape[-1]))
        flat = idx.reshape(-1)
        counts = torch.zeros(mem.num_slots, device=flat.device).scatter_add_(
            0, flat, torch.ones(flat.shape, device=flat.device))
        used = (counts > 0).float().mean().item()
        p = counts / counts.sum()
        effective = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item() / mem.num_slots
        gate = mem.gate.detach().abs().mean().item()
        self.train(was_training)
        return (f"  memory -> slots used: {used:.1%} | evenly-used slots: {effective:.1%} "
                f"| mean |gate|: {gate:.4f}")

    def print_parameters(self):
        """Print total and trainable parameter counts."""

        def format_count(n):
            for unit in ["", "K", "M", "B", "T"]:
                if n < 1000:
                    return f"{n:.2f}{unit}"
                n /= 1000

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print(f"Total parameters:     {format_count(total):>10}")
        print(f"Trainable parameters: {format_count(trainable):>10}")

if __name__ == "__main__":
    import time
    from omegaconf import OmegaConf
    from tokenizers import Tokenizer

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    tokenizer = Tokenizer.from_file("tokenizer.json")
    config = OmegaConf.load("configs/model/small.yaml")
    config.vocab_size = tokenizer.get_vocab_size()

    model = Model(config).to(device)
    model.load("datasets/fineweb-edu-100M/latest.pt")

    print(model.state_dict()['tok_emb.weight'].shape)

    model.eval()
    print(model.config)
    model.print_parameters()

    while True:
        try:
            text = input("Prompt: ")
            print("...",end="")
            output = model.generate(text, tokenizer, max_output_tokens=512, stream=True)
        except:
            print("[Interrupted]\n", end="")
            pass
        print()