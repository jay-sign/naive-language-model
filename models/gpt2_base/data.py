import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset


class CausalLMDataset(Dataset):
    """
    Dataset for training causal language models on tokenized text.

    Expects one `.npy` file or a directory of `.npy` shards containing a
    1D stream of token IDs. The tokens should already be produced by the
    tokenizer, with documents separated by the appropriate end-of-text or
    end-of-sequence token when needed.

    The dataset reads the files using memory mapping, so the entire token
    dataset does not need to be loaded into RAM.

    Each sample contains `context_window` input tokens and the same sequence
    shifted by one token as the target for next-token prediction.

    When using multiple shards, the shards should be consecutive parts of
    the same token stream and their boundaries should not split a training
    sequence. For the most consistent results, use `create_shards()` from
    this module to create the `.npy` shards.

    Args:
        path: Path to a `.npy` file or a directory containing `.npy` shards.
        context_window: Number of tokens used as input for each sample.

    Returns:
        A pair of tensors `(x, y)` for each sample, where `x` contains the
        input tokens and `y` contains the corresponding next-token targets.
    """
    def __init__(
        self,
        path: str | Path,
        context_window: int,
    ):
        super().__init__()

        self.path = Path(path)
        self.context_window = context_window

        if context_window <= 0:
            raise ValueError(
                "context_window must be > 0"
            )

        # Find shards
        if self.path.is_file():
            files = [self.path]

        elif self.path.is_dir():
            files = sorted(self.path.glob("*.npy"))

            if not files:
                raise ValueError(
                    f"No .npy files found in {self.path}"
                )

        else:
            raise ValueError(
                f"Invalid path: {self.path}"
            )

        # Memory-map shards
        self.shards = [
            np.load(file, mmap_mode="r")
            for file in files
        ]

        # Number of complete training sequences in each shard
        self.samples_per_shard = np.array(
            [
                (len(shard) - 1) // context_window
                for shard in self.shards
            ],
            dtype=np.int64,
        )

        # Global sample boundaries
        self.cumulative_samples = np.cumsum(
            self.samples_per_shard
        )

        self.num_samples = int(
            self.cumulative_samples[-1]
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index: int):

        if index < 0 or index >= self.num_samples:
            raise IndexError(
                f"Index {index} out of range for dataset "
                f"with {self.num_samples} samples"
            )

        # Find shard containing this sample
        shard_idx = np.searchsorted(
            self.cumulative_samples,
            index,
            side="right",
        )

        # Convert global index → local shard index
        if shard_idx == 0:
            local_index = index
        else:
            local_index = (
                index
                - self.cumulative_samples[shard_idx - 1]
            )

        data = self.shards[shard_idx]

        # Convert sample index → token offset
        start = local_index * self.context_window

        # +1 because target is shifted by one token
        sequence = data[
            start : start + self.context_window + 1
        ]

        # Next-token prediction
        x = torch.from_numpy(
            sequence[:-1].astype(np.int64)
        )

        y = torch.from_numpy(
            sequence[1:].astype(np.int64)
        )

        return x, y


def create_shards(
    tokens,
    output_dir,
    context_window,
    samples_per_shard=10_000,
):
    """
    Create flat token shards whose boundaries always
    fall between complete training samples.

    Each sample uses:
        context_window input tokens
        + 1 target token

    Consecutive samples overlap by one token.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if context_window <= 0:
        raise ValueError(
            "context_window must be > 0"
        )

    if samples_per_shard <= 0:
        raise ValueError(
            "samples_per_shard must be > 0"
        )

    tokens = np.asarray(tokens)

    # Number of complete samples.
    #
    # Sample layout:
    #
    # sample 0 → tokens [0 : context_window + 1]
    # sample 1 → tokens [context_window : 2*context_window + 1]
    #
    num_samples = (
        (len(tokens) - 1) // context_window
    )

    if num_samples <= 0:
        raise ValueError(
            "Not enough tokens for one complete sample"
        )

    # Number of tokens needed to represent all samples.
    #
    # Last sample ends at:
    #
    # (num_samples - 1) * context_window
    # + context_window
    #
    # = num_samples * context_window
    #
    usable_tokens = (
        num_samples * context_window + 1
    )

    tokens = tokens[:usable_tokens]

    # Number of tokens consumed by each shard.
    #
    # Important:
    # We store a FLAT token stream, not [N, T].
    tokens_per_shard = (
        samples_per_shard * context_window
    )

    for shard_idx, sample_start in enumerate(
        range(
            0,
            num_samples,
            samples_per_shard,
        )
    ):

        sample_count = min(
            samples_per_shard,
            num_samples - sample_start,
        )

        token_start = (
            sample_start * context_window
        )

        # We need +1 for the final target token.
        token_end = (
            token_start
            + sample_count * context_window
            + 1
        )

        shard = tokens[
            token_start:token_end
        ]

        np.save(
            output_dir
            / f"shard_{shard_idx:05d}.npy",
            shard,
        )