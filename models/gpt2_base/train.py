import math
import os
import random

import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
# Selects the notebook widget renderer under Jupyter and the terminal renderer
# elsewhere, with the same public tqdm API in both environments.
from tqdm.auto import tqdm

from data import CausalLMDataset
from model import Model


class Trainer:
    def __init__(self, config, device):
        self.config = config
        self.cfg = config.train
        self.device = device

        self.rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))
        self.is_distributed = dist.is_initialized()
        self.is_master = self.rank == 0

        self._validate_config()
        self._seed_fresh_process()
        self._validate_paths()

        tokenizer = Tokenizer.from_file(self.config.tokenizer.path)
        self.config.model.vocab_size = tokenizer.get_vocab_size()

        self.checkpoint_path = self.cfg.checkpoint_path
        self.best_checkpoint_path = self.cfg.best_checkpoint_path
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.cooldown_start = None
        self.cooldown_steps = None
        self.steps_per_epoch = None
        self.resumed_steps_per_epoch = None
        self.val_loader = None

        model = Model(config=self.config.model).to(self.device)
        self.raw_model = model
        self.optimizer = self._make_optimizer()

        # Restoring before DDP lets DDP's initial broadcast distribute the
        # restored model state from rank 0 to every worker.
        self._resume_training()

        if self.is_distributed:
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )

        self.model = torch.compile(model)

    # ------------------------------------------------------------------ #
    # Setup and state
    # ------------------------------------------------------------------ #
    def _validate_config(self):
        if self.cfg.total_epochs <= 0:
            raise ValueError("train.total_epochs must be > 0.")
        if self.cfg.run_epochs is not None and self.cfg.run_epochs <= 0:
            raise ValueError("train.run_epochs must be null or > 0.")
        if self.cfg.learning_rate <= 0 or self.cfg.min_lr <= 0:
            raise ValueError("train.learning_rate and train.min_lr must be > 0.")
        if self.cfg.min_lr > self.cfg.learning_rate:
            raise ValueError("train.min_lr must not exceed train.learning_rate.")
        if self.cfg.warmup_steps < 0:
            raise ValueError("train.warmup_steps must be >= 0.")
        if self.cfg.cooldown_steps is not None and self.cfg.cooldown_steps <= 0:
            raise ValueError("train.cooldown_steps must be null or > 0.")
        if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm <= 0:
            raise ValueError("train.grad_clip_norm must be null or > 0.")
        if not 0 <= self.cfg.val_fraction < 1:
            raise ValueError("train.val_fraction must be in the range [0, 1).")

    def _seed_fresh_process(self):
        """Seed a new run; resumed runs replace this with checkpoint RNG state."""
        seed = int(self.cfg.seed) + self.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def _validate_paths(self):
        for key, path in (
            ("tokenizer.path", self.config.tokenizer.path),
            ("train.dataset_path", self.cfg.dataset_path),
        ):
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Missing or invalid '{key}': {path}")

    def _make_optimizer(self):
        # Apply weight decay to matrix weights only. Biases and RMSNorm scales
        # are one-dimensional and should not be regularized this way.
        parameters = [parameter for parameter in self.raw_model.parameters() if parameter.requires_grad]
        decay = [parameter for parameter in parameters if parameter.dim() >= 2]
        no_decay = [parameter for parameter in parameters if parameter.dim() < 2]

        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.cfg.learning_rate,
            betas=tuple(self.cfg.betas),
            fused=True,
        )

    def _resume_training(self):
        """Restore every state that affects the next optimizer update."""
        resume_from = self.cfg.resume_from
        if not resume_from:
            return
        if not os.path.exists(resume_from):
            raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")

        checkpoint = torch.load(resume_from, map_location=self.device, weights_only=True)
        required_keys = {
            "model",
            "optimizer",
            "epoch",
            "global_step",
            "rng_states",
            "steps_per_epoch",
        }
        missing_keys = required_keys.difference(checkpoint)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(
                f"Checkpoint predates resumable training state and cannot resume exactly; missing: {missing}."
            )

        self.raw_model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.cooldown_start = checkpoint.get("cooldown_start")
        self.cooldown_steps = checkpoint.get("cooldown_steps")
        self.resumed_steps_per_epoch = checkpoint["steps_per_epoch"]
        self._restore_rng_state(checkpoint["rng_states"])

        if self.is_master:
            print(
                f"Resumed from {resume_from} "
                f"(completed epoch {self.start_epoch}, step {self.global_step})."
            )

    def _local_rng_state(self):
        numpy_state = np.random.get_state()
        return {
            "python": random.getstate(),
            "numpy_name": numpy_state[0],
            "numpy_keys": torch.from_numpy(numpy_state[1].copy()),
            "numpy_position": int(numpy_state[2]),
            "numpy_has_gauss": int(numpy_state[3]),
            "numpy_cached_gaussian": float(numpy_state[4]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device).cpu(),
        }

    def _all_rng_states(self):
        local_state = self._local_rng_state()
        if not self.is_distributed:
            return [local_state]

        states = [None] * self.world_size
        dist.all_gather_object(states, local_state)
        return states

    def _restore_rng_state(self, states):
        if not isinstance(states, list) or len(states) != self.world_size:
            raise ValueError("Checkpoint RNG state does not match the current world size.")

        state = states[self.rank]
        random.setstate(state["python"])
        np.random.set_state(
            (
                state["numpy_name"],
                state["numpy_keys"].cpu().numpy().astype(np.uint32, copy=False),
                state["numpy_position"],
                state["numpy_has_gauss"],
                state["numpy_cached_gaussian"],
            )
        )
        torch.set_rng_state(state["torch"].cpu())
        torch.cuda.set_rng_state(state["cuda"].cpu(), device=self.device)

    def save_checkpoint(self, path, epoch):
        """Save an epoch-boundary checkpoint after collecting every rank's RNG."""
        if not path:
            return

        rng_states = self._all_rng_states()
        if not self.is_master:
            return

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        state = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "cooldown_start": self.cooldown_start,
            "cooldown_steps": self.cooldown_steps,
            "steps_per_epoch": self.steps_per_epoch,
            "rng_states": rng_states,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }

        temporary_path = path + ".tmp"
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)

    # ------------------------------------------------------------------ #
    # Optimization
    # ------------------------------------------------------------------ #
    def _configure_cooldown(self):
        """Start a final cooldown only when one is explicitly requested."""
        requested_steps = self.cfg.cooldown_steps
        if requested_steps is None:
            if self.cooldown_start is not None:
                raise ValueError(
                    "The resumed checkpoint is already cooling down; keep train.cooldown_steps unchanged."
                )
            return

        if self.cooldown_start is None:
            self.cooldown_start = max(self.global_step, self.cfg.warmup_steps)
            self.cooldown_steps = int(requested_steps)
        elif self.cooldown_steps != requested_steps:
            raise ValueError(
                "train.cooldown_steps cannot change after a cooldown has started."
            )

    def learning_rate_at(self, step):
        """Warm up, hold the peak rate, then optionally cosine-cool down."""
        if step < self.cfg.warmup_steps:
            return self.cfg.learning_rate * (step + 1) / max(1, self.cfg.warmup_steps)

        if self.cooldown_start is None or step < self.cooldown_start:
            return self.cfg.learning_rate

        progress = min(1.0, (step - self.cooldown_start) / self.cooldown_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr + (self.cfg.learning_rate - self.cfg.min_lr) * cosine

    def _set_learning_rate(self):
        learning_rate = self.learning_rate_at(self.global_step)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    @staticmethod
    def _format_learning_rate(learning_rate):
        """Keep a small progress bar readable without hiding LR precision."""
        return f"{learning_rate:.2e}".replace("e-0", "e-").replace("e+0", "e+")

    def _progress_bar(self, epoch, total_steps):
        """Create one calm, adaptive progress display for terminals and notebooks."""
        return tqdm(
            total=total_steps,
            desc=f"E{epoch + 1}/{self.cfg.total_epochs}",
            # Keep metrics before the flexible-width bar. On narrow terminals
            # tqdm reduces the bar before it truncates them.
            bar_format="{desc} {postfix} {percentage:3.0f}%|{bar}| "
            "{n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            unit="step",
            unit_scale=True,
            dynamic_ncols=True,
            mininterval=0.5,
            smoothing=0.1,
            colour="green",
            leave=True,
        )

    def train_step(self, x, y):
        learning_rate = self._set_learning_rate()
        self.optimizer.zero_grad(set_to_none=True)

        logits = self.model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
        )
        loss.backward()

        grad_norm = None
        if self.cfg.grad_clip_norm is not None:
            grad_norm = nn.utils.clip_grad_norm_(
                self.raw_model.parameters(),
                max_norm=self.cfg.grad_clip_norm,
                error_if_nonfinite=True,
            )

        self.optimizer.step()
        self.global_step += 1
        return loss.detach(), learning_rate, grad_norm

    # ------------------------------------------------------------------ #
    # Data and evaluation
    # ------------------------------------------------------------------ #
    def make_loader(self, dataset, *, shuffle, drop_last):
        sampler = None
        if self.is_distributed:
            # Avoid duplicate validation samples. At most world_size - 1
            # samples are omitted when the split is not evenly divisible.
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=shuffle,
                drop_last=True,
            )

        worker_kwargs = {}
        if self.cfg.num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": self.cfg.prefetch_factor,
                "persistent_workers": True,
            }

        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            drop_last=drop_last,
            pin_memory=True,
            **worker_kwargs,
        )

    @torch.inference_mode()
    def evaluate(self):
        """Return token-weighted validation loss, averaged across all ranks."""
        self.model.eval()
        totals = torch.zeros(2, device=self.device, dtype=torch.float64)

        try:
            for x, y in self.val_loader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                logits = self.model(x)
                loss_sum = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    reduction="sum",
                )
                totals[0] += loss_sum
                totals[1] += y.numel()

            if self.is_distributed:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)

            if totals[1].item() == 0:
                raise RuntimeError("Validation loader produced no tokens.")
            return (totals[0] / totals[1]).item()
        finally:
            self.model.train()

    def run_validation(self, epoch):
        val_loss = self.evaluate()
        improved = val_loss < self.best_val_loss

        if improved:
            self.best_val_loss = val_loss
            self.save_checkpoint(self.best_checkpoint_path, epoch)

        if self.is_master:
            message = f"Validation loss: {val_loss:.4f} (perplexity: {math.exp(min(val_loss, 20)):.2f})"
            if improved:
                message += "  * new best"
            print(message)

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def run(self):
        dataset = CausalLMDataset(
            path=self.cfg.dataset_path,
            context_window=self.config.model.context_window,
        )
        num_val = int(len(dataset) * self.cfg.val_fraction)
        if self.cfg.val_fraction and num_val == 0:
            raise ValueError("Validation split is empty; increase val_fraction or use more data.")

        train_set = Subset(dataset, range(0, len(dataset) - num_val))
        val_set = Subset(dataset, range(len(dataset) - num_val, len(dataset))) if num_val else None
        train_loader = self.make_loader(train_set, shuffle=True, drop_last=True)
        self.val_loader = self.make_loader(val_set, shuffle=False, drop_last=False) if val_set else None

        if len(train_loader) == 0:
            raise ValueError("Training loader has no complete batches; lower batch_size or use more data.")
        if self.val_loader is not None and len(self.val_loader) == 0:
            if self.is_master:
                print("Validation split is too small for the number of DDP ranks; skipping validation.")
            self.val_loader = None

        self.steps_per_epoch = len(train_loader)
        if (
            self.resumed_steps_per_epoch is not None
            and self.resumed_steps_per_epoch != self.steps_per_epoch
        ):
            raise ValueError(
                "The resumed run has a different number of training steps per epoch. "
                "Keep the dataset, batch size, and world size unchanged for an exact resume."
            )
        if self.resumed_steps_per_epoch is not None:
            expected_step = self.start_epoch * self.steps_per_epoch
            if self.global_step != expected_step:
                raise ValueError(
                    "Checkpoint global_step is inconsistent with its completed epoch count; "
                    "only epoch-boundary checkpoints can resume this trainer exactly."
                )

        self._configure_cooldown()
        if self.start_epoch >= self.cfg.total_epochs:
            if self.is_master:
                print(f"Training is already complete at epoch {self.start_epoch}/{self.cfg.total_epochs}.")
            return

        if self.cfg.run_epochs is None:
            end_epoch = self.cfg.total_epochs
        else:
            end_epoch = min(self.start_epoch + self.cfg.run_epochs, self.cfg.total_epochs)

        if self.is_master:
            print(
                f"Training epochs {self.start_epoch + 1}–{end_epoch} of {self.cfg.total_epochs} "
                f"({len(train_loader):,} steps/epoch, starting at step {self.global_step:,})."
            )
            if self.cooldown_start is not None:
                print(
                    f"Cooldown: step {self.cooldown_start:,} → "
                    f"{self.cooldown_start + self.cooldown_steps:,}."
                )

        for epoch in range(self.start_epoch, end_epoch):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            progress_bar = None
            if self.is_master:
                progress_bar = self._progress_bar(epoch, len(train_loader))

            for step_in_epoch, (x, y) in enumerate(train_loader):
                loss, learning_rate, grad_norm = self.train_step(
                    x.to(self.device, non_blocking=True),
                    y.to(self.device, non_blocking=True),
                )

                if self.is_master:
                    progress_bar.update(1)
                    if (
                        self.global_step % self.cfg.log_interval == 0
                        or step_in_epoch + 1 == len(train_loader)
                    ):
                        # Keep the always-useful metrics on one line. The bar
                        # contracts to fit the terminal instead of truncating LR.
                        metrics = (
                            f"lr={self._format_learning_rate(learning_rate)} "
                            f"loss={loss.item():.4f}"
                        )
                        progress_bar.set_postfix_str(metrics)

            if progress_bar is not None:
                progress_bar.close()

            # All checkpoints occur after a complete epoch. A resume always
            # begins at the same data boundary as an uninterrupted run.
            if self.val_loader is not None:
                self.run_validation(epoch)

            self.save_checkpoint(self.checkpoint_path, epoch)
            if self.is_master and self.checkpoint_path:
                print(f"Saved checkpoint to {self.checkpoint_path}")


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer requires CUDA, but no CUDA device is available.")

    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    if local_rank < 0 or local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} does not identify an available CUDA device "
            f"(found {torch.cuda.device_count()})."
        )

    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device)

    try:
        Trainer(config, device).run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
