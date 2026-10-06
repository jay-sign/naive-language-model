import torch
import torch.nn as nn

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        assert config.emb_dim % config.num_heads == 0

        self.num_heads = config.num_heads
        self.head_dim = config.emb_dim // config.num_heads

        # Compute Q, K and V in one matrix multiplication.
        self.qkv = nn.Linear(
            config.emb_dim,
            3 * config.emb_dim,
            bias=False
        )

        # Mix information from all heads.
        self.proj = nn.Linear(
            config.emb_dim,
            config.emb_dim,
            bias=False
        )

    def forward(self, x):
        B, T, C = x.shape

        # (B, T, C) -> (B, T, 3C)
        qkv = self.qkv(x)

        # (B, T, 3C)
        # -> (B, T, 3, H, D)
        qkv = qkv.view(
            B, T,
            3,
            self.num_heads,
            self.head_dim
        )

        # (B, T, 3, H, D)
        # -> (3, B, H, T, D)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        Q, K, V = qkv.unbind(0)

        # Optimized causal scaled dot-product attention.
        out = nn.functional.scaled_dot_product_attention(
            Q, K, V,
            is_causal=True
        )

        # (B, H, T, D) -> (B, T, H, D)
        out = out.transpose(1, 2)

        # (B, T, H, D) -> (B, T, C)
        out = out.contiguous().view(B, T, C)

        return self.proj(out)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.norm_0 = nn.LayerNorm(self.config.emb_dim)

        self.attn = CausalSelfAttention(config)

        self.norm_1 = nn.LayerNorm(self.config.emb_dim)

        self.ffn = nn.Sequential(
            nn.Linear(self.config.emb_dim, self.config.emb_dim * 4),
            nn.GELU(),
            nn.Linear(self.config.emb_dim * 4, self.config.emb_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm_0(x))
        x = x + self.ffn(self.norm_1(x))
        return x


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.vocab_size is None:
            raise ValueError(
                "vocab_size is missing. Set it from the tokenizer before creating the model."
            )

        self.config = config

        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.emb_dim)
        self.pos_emb = nn.Embedding(self.config.context_window, self.config.emb_dim)

        self.blocks = nn.ModuleList([Block(self.config) for i in range(self.config.num_blocks)])

        self.norm = nn.LayerNorm(self.config.emb_dim)

        self.out = nn.Linear(self.config.emb_dim, self.config.vocab_size)

        # Weight sharing
        self.tok_emb.weight = self.out.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        assert x.shape[-1] <= self.config.context_window, \
            f"Sequence length {x.shape[-1]} exceeds context window {self.config.context_window}"

        tok_emb = self.tok_emb(x)
        pos_emb = self.pos_emb(torch.arange(0, x.shape[-1], device=x.device))

        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = self.out(x)
        return x

if __name__ == "__main__":
    import time
    import hydra

    @hydra.main(config_path="configs", config_name="config", version_base=None)
    def main(config):
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        config = config.model
        config.vocab_size = 10_257

        model = Model(config).to(device)
        # model = torch.compile(model)

        s = time.time()
        test_input = torch.randint(0, config.vocab_size, (4, config.context_window)).to(device)
        preds = model.forward(test_input)
        print(f"done in {time.time() - s:.4f}s")
        print(preds.shape)

    main()
