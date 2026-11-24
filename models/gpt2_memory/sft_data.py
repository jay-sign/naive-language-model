"""SFT dataset (single-turn): one <|question|> q <|answer|> a <|endoftext|> example per row.

Folder written by the SFT data tokenizer notebook (sft-data-tokenizer.ipynb):
  tokens.npy       flat uint32 stream, examples back to back (like your pretraining dataset.npy,
                   but every example is  <|question|> q <|answer|> a <|endoftext|> )
  offsets.npy      int64, example i = tokens[offsets[i] : offsets[i+1]]
  prompt_lens.npy  int32, how many leading tokens of example i are the prompt (<|question|> q <|answer|>)
  meta.json        ctx, tokenizer hash, sources, counts

Training rows are padded to context_window+1; the loss covers only the answer + EOS.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE = -100   # nn.functional.cross_entropy skips this label by default
PAD_ID = 0      # <|endoftext|>; padded positions are never in the loss


class SFTDataset(Dataset):
    def __init__(self, path, context_window):
        super().__init__()
        self.dir = Path(path)
        self.ctx = int(context_window)

        for name in ("tokens.npy", "offsets.npy", "prompt_lens.npy"):
            if not (self.dir / name).is_file():
                raise FileNotFoundError(
                    f"{self.dir} is not an SFT dataset folder ({name} missing). "
                    f"Create it with sft-data-tokenizer.ipynb."
                )
        meta_path = self.dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        self.offsets = np.load(self.dir / "offsets.npy")
        self.prompt_lens = np.load(self.dir / "prompt_lens.npy")

        longest = int(np.diff(self.offsets).max())
        if longest > self.ctx + 1:
            raise ValueError(
                f"Dataset has examples of {longest} tokens but the model context_window is {self.ctx} "
                f"(prepared for ctx={self.meta.get('ctx', '?')}). Re-run sft-data-tokenizer.ipynb with CTX={self.ctx}."
            )
        self.tokens = None  # opened lazily so every DataLoader worker gets its own mmap

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        if self.tokens is None:
            self.tokens = np.load(self.dir / "tokens.npy", mmap_mode="r")
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        n, prompt = e - s, int(self.prompt_lens[i])

        seq = np.full(self.ctx + 1, PAD_ID, dtype=np.int64)
        lab = np.full(self.ctx + 1, IGNORE, dtype=np.int64)
        seq[:n] = self.tokens[s:e]
        lab[prompt:n] = seq[prompt:n]               # answer tokens + EOS; prompt and padding stay ignored

        seq, lab = torch.from_numpy(seq), torch.from_numpy(lab)
        return seq[:-1], lab[1:]                    # input, target (-100 where ignored)

    def check_tokenizer(self, tokenizer_path):
        """Fail early if this data was tokenized with a different tokenizer file."""
        expected = self.meta.get("tokenizer_sha256")
        if not expected:
            return
        actual = hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Tokenizer mismatch: {tokenizer_path} is not the tokenizer this dataset was built with. "
                f"Training on it would silently produce garbage. Re-run sft-data-tokenizer.ipynb with this tokenizer."
            )

    def describe(self):
        m = self.meta
        srcs = ", ".join(s["source"] for s in m.get("sources", [])) or "unknown sources"
        share = m.get("answer_token_share")
        return (
            f"SFT data '{self.dir.name}': {len(self):,} examples, {m.get('num_tokens', 0):,} tokens"
            + (f" ({share:.0%} answer tokens)" if share is not None else "")
            + f", prepared for ctx={m.get('ctx', '?')}; sources: {srcs}"
        )
