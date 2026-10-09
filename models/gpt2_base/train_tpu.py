"""
Train the GPT-2 style model on TPU with PyTorch/XLA (PJRT runtime).

One worker process per TPU core is spawned automatically:

    python train_tpu.py tokenizer.path=path/to/tokenizer.json train.dataset_path=path/to/dataset.npy

Optional settings that are not in the YAML configs (pass them with a leading '+'):

    +train.seed=1337            RNG seed (same on every core -> identical initial weights)
    +train.weight_decay=0.1     AdamW weight decay (applied to 2-D weights only)
    +train.grad_clip=1.0        Max global gradient norm (0 disables clipping)
    +train.warmup_steps=N       Linear LR warmup steps (default: 5% of total steps)
    +train.min_lr_ratio=0.1     Cosine decay ends at learning_rate * min_lr_ratio
    +train.val_fraction=0.1     Tail fraction of the dataset held out for eval (0 disables)
    +train.log_interval=10      Steps between loss syncs to the host
    +train.checkpoint_path=checkpoints/gpt2_base_tpu.pt   (empty string disables saving)
"""
import math
import os

import hydra
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tokenizers import Tokenizer
from tqdm import tqdm

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.runtime as xr

from data import CausalLMDataset
from model import Model


def _opt(config, key, default):
    """Read an optional config key (safe with Hydra's struct mode)."""
    return OmegaConf.select(config, key, default=default)


class Trainer:
    def __init__(self, config):
        self.config = config

        # TPU device & core assignment (PJRT runtime APIs; xm.xrt_world_size /
        # xm.get_ordinal were removed from recent torch_xla releases)
        self.device = torch_xla.device()
        self.world_size = xr.world_size()
        self.rank = xr.global_ordinal()
        self.is_master = xm.is_master_ordinal()

        # Optional hyperparameters
        self.seed = _opt(config, "train.seed", 1337)
        self.weight_decay = _opt(config, "train.weight_decay", 0.1)
        self.grad_clip = _opt(config, "train.grad_clip", 1.0)
        self.warmup_steps = _opt(config, "train.warmup_steps", None)
        self.min_lr_ratio = _opt(config, "train.min_lr_ratio", 0.1)
        self.val_fraction = _opt(config, "train.val_fraction", 0.1)
        self.log_interval = max(1, _opt(config, "train.log_interval", 10))
        self.checkpoint_path = _opt(config, "train.checkpoint_path", "checkpoints/gpt2_base_tpu.pt")

        # There is no DDP wrapper on TPU to sync initial weights, so every core
        # must build the model from the same seed or the replicas diverge.
        torch.manual_seed(self.seed)

        # Tokenizer & vocab size
        tokenizer = Tokenizer.from_file(self.config.tokenizer.path)
        self.config.model.vocab_size = tokenizer.get_vocab_size()

        # Model. No torch.compile here: XLA's lazy tensor mode already traces
        # forward + backward + optimizer into a single compiled graph per step.
        model = Model(config=self.config.model).to(self.device)

        # Extra safety: copy core 0's weights to every core.
        xm.broadcast_master_param(model)
        self.model = model

        # Device RNG (e.g. dropout masks) should differ per core.
        xm.set_rng_state(self.seed + self.rank, device=self.device)

        # Optimizer: weight decay only on 2-D weights (matmuls / embeddings),
        # not on biases or LayerNorm parameters.
        decay, no_decay = [], []
        for p in self.model.parameters():
            if p.requires_grad:
                (decay if p.dim() >= 2 else no_decay).append(p)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.config.train.learning_rate,
            betas=(0.9, 0.95),
        )

        self.scheduler = None  # created in run(), once the number of steps is known
        self.global_step = 0

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def loss_fn(self, logits, labels, reduction="mean"):
        # Compute the loss in fp32 even though the forward pass runs in bf16.
        return nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction=reduction,
        )

    def _make_loader(self, dataset, shuffle, drop_last):
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
            seed=self.seed,
            drop_last=drop_last,
        )

        num_workers = self.config.train.num_workers
        worker_kwargs = {}
        if num_workers > 0:
            # These options are only valid when worker processes are used.
            worker_kwargs = dict(
                prefetch_factor=self.config.train.prefetch_factor,
                persistent_workers=True,
            )

        cpu_loader = DataLoader(
            dataset,
            batch_size=self.config.train.batch_size,
            sampler=sampler,
            num_workers=num_workers,
            drop_last=drop_last,  # fixed batch shapes avoid XLA recompilation
            **worker_kwargs,
        )

        # MpDeviceLoader asynchronously pushes batches into TPU memory and
        # calls mark_step() after every batch.
        return sampler, cpu_loader, pl.MpDeviceLoader(cpu_loader, self.device)

    def _make_scheduler(self, total_steps):
        warmup = self.warmup_steps
        if warmup is None:
            warmup = max(1, int(0.05 * total_steps))
        warmup = max(1, min(warmup, total_steps))
        min_ratio = self.min_lr_ratio

        def lr_lambda(step):
            # Linear warmup, then cosine decay down to min_lr_ratio * lr.
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    @staticmethod
    def _log(progress_bar, loss, grad_norm, lr):
        # Runs as an XLA step closure, i.e. after the step's graph has executed,
        # so .item() only copies an already-computed value to the host.
        msg = f"loss: {loss.item():.4f}, lr: {lr:.2e}"
        if grad_norm is not None:
            msg += f", gnorm: {grad_norm.item():.2f}"
        progress_bar.set_postfix_str(msg)

    # ------------------------------------------------------------------ #
    # Train / eval
    # ------------------------------------------------------------------ #
    def train_step(self, x, y):
        self.optimizer.zero_grad(set_to_none=True)

        # bf16 autocast: TPUs' matrix units are built for bfloat16.
        with torch.autocast("xla", dtype=torch.bfloat16):
            logits = self.model(x)
        loss = self.loss_fn(logits, y)
        loss.backward()

        # All-reduce gradients across cores *before* clipping so that the
        # clipping uses the global gradient norm (xm.optimizer_step would
        # reduce + step in one call, leaving no place to clip correctly).
        xm.reduce_gradients(self.optimizer)

        grad_norm = None
        if self.grad_clip and self.grad_clip > 0:
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()

        return loss.detach(), grad_norm, lr

    @torch.no_grad()
    def evaluate(self, loader):
        """Token-weighted mean validation loss across all cores."""
        self.model.eval()

        loss_sum = torch.zeros((), device=self.device)
        num_tokens = 0
        for x, y in loader:
            with torch.autocast("xla", dtype=torch.bfloat16):
                logits = self.model(x)
            loss_sum += self.loss_fn(logits, y, reduction="sum")
            num_tokens += y.numel()

        # Every core sees the same number of tokens (DistributedSampler pads),
        # so the global mean is sum / (tokens_per_core * world_size).
        loss_sum = xm.all_reduce(xm.REDUCE_SUM, loss_sum)

        self.model.train()
        return loss_sum.item() / max(1, num_tokens * self.world_size)

    def save_checkpoint(self, epoch):
        if not self.checkpoint_path:
            return

        directory = os.path.dirname(self.checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        # xm.save must be called on every core; it moves tensors to CPU and
        # only the master ordinal writes the file.
        xm.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": epoch,
                "global_step": self.global_step,
                "config": OmegaConf.to_container(self.config, resolve=True),
            },
            self.checkpoint_path,
        )

    def run(self):
        dataset = CausalLMDataset(
            path=self.config.train.dataset_path,
            context_window=self.config.model.context_window,
        )

        # Contiguous tail split so validation text is never seen in training.
        n = len(dataset)
        n_val = int(n * self.val_fraction) if self.val_fraction else 0
        train_set = Subset(dataset, range(0, n - n_val))
        val_set = Subset(dataset, range(n - n_val, n)) if n_val > 0 else None

        train_sampler, train_cpu_loader, train_loader = self._make_loader(
            train_set, shuffle=True, drop_last=True
        )
        val_loader = None
        if val_set is not None:
            _, _, val_loader = self._make_loader(val_set, shuffle=False, drop_last=False)

        steps_per_epoch = len(train_cpu_loader)
        if steps_per_epoch == 0:
            raise ValueError(
                f"Not enough training samples ({len(train_set)}) for one step with "
                f"batch_size={self.config.train.batch_size} on {self.world_size} cores. "
                "Lower train.batch_size or use more data."
            )

        epochs = self.config.train.total_epochs
        total_steps = steps_per_epoch * epochs
        self.scheduler = self._make_scheduler(total_steps)

        if self.is_master:
            num_params = sum(p.numel() for p in self.model.parameters())
            global_batch = self.config.train.batch_size * self.world_size
            print(
                f"Params: {num_params / 1e6:.1f}M | cores: {self.world_size} | "
                f"global batch: {global_batch} seqs "
                f"({global_batch * self.config.model.context_window:,} tokens) | "
                f"train samples: {len(train_set)} | val samples: {n_val} | "
                f"steps/epoch: {steps_per_epoch} | total steps: {total_steps}"
            )

        tqdm.format_interval = lambda t: f"{int(t)}s"

        for epoch in range(epochs):
            train_sampler.set_epoch(epoch)

            progress_bar = None
            if self.is_master:
                progress_bar = tqdm(
                    total=steps_per_epoch,
                    desc=f"Epoch {epoch + 1}/{epochs}",
                    bar_format="{desc}:{percentage:3.0f}%|{bar}|  {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_inv_fmt}{postfix}]",
                    unit="step",
                    colour="green",
                )

            for i, (x, y) in enumerate(train_loader):
                loss, grad_norm, lr = self.train_step(x, y)
                self.global_step += 1

                if self.is_master:
                    progress_bar.update(1)
                    # Never call loss.item() directly here: it would force core 0
                    # to execute a partial graph early (extra compute + recompiles).
                    if self.global_step % self.log_interval == 0 or i == steps_per_epoch - 1:
                        xm.add_step_closure(
                            self._log, args=(progress_bar, loss, grad_norm, lr)
                        )

            if progress_bar is not None:
                progress_bar.close()

            if val_loader is not None:
                val_loss = self.evaluate(val_loader)
                if self.is_master:
                    print(
                        f"Epoch {epoch + 1}: val loss {val_loss:.4f} "
                        f"(ppl {math.exp(min(val_loss, 20)):.2f})"
                    )

            self.save_checkpoint(epoch)
            if self.is_master and self.checkpoint_path:
                print(f"Saved checkpoint to {self.checkpoint_path}")


def _mp_fn(index, config):
    trainer = Trainer(config)
    trainer.run()


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):
    # Validate before spawning worker processes
    for key, path in [("tokenizer.path", config.tokenizer.path),
                      ("train.dataset_path", config.train.dataset_path)]:
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Missing or invalid '{key}': {path}")

    # Spawns 1 worker process per TPU core (e.g. 8 processes on TPU)
    xmp.spawn(_mp_fn, args=(config,))


if __name__ == "__main__":
    main()
