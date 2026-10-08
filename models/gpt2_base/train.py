import math
import os
import random
from dataclasses import asdict, dataclass
from itertools import islice

import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    DistributedSampler,
    RandomSampler,
    Sampler,
    SequentialSampler,
    Subset,
)
from tqdm.auto import tqdm

from data import CausalLMDataset
from model import Model


@dataclass
class TrainingState:
    """Everything required to identify the next optimizer update."""

    global_step: int = 0
    epoch: int = 0
    step_in_epoch: int = 0
    best_val_loss: float = float("inf")
    last_eval_step: int = 0
    cooldown_start: int | None = None
    cooldown_steps: int | None = None


class ResumableBatchSampler(Sampler[list[int]]):
    """Yield the full batches remaining in one deterministic epoch order."""

    def __init__(self, sampler, batch_size, start_batch):
        self.batches = BatchSampler(sampler, batch_size=batch_size, drop_last=True)
        self.start_batch = start_batch
        if not 0 <= start_batch <= len(self.batches):
            raise ValueError(
                f"start_batch must be in [0, {len(self.batches)}], got {start_batch}."
            )

    def __iter__(self):
        return islice(iter(self.batches), self.start_batch, None)

    def __len__(self):
        return len(self.batches) - self.start_batch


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

        self.state = TrainingState()
        self.steps_per_epoch = None
        self.val_loader = None
        self.resumed_steps_per_epoch = None
        self.resumed_contract = None

        model = Model(config=self.config.model).to(self.device)
        self.raw_model = model
        self.optimizer = self._make_optimizer()

        # Restore before DDP so its initial broadcast shares rank 0's restored
        # weights with every worker.
        self._resume_training()

        if self.is_distributed:
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )
        self.model = torch.compile(model)

    # ------------------------------------------------------------------ #
    # Setup and resume
    # ------------------------------------------------------------------ #
    def _validate_config(self):
        if self.cfg.total_steps <= 0:
            raise ValueError("train.total_steps must be > 0.")
        if self.cfg.run_steps is not None and self.cfg.run_steps <= 0:
            raise ValueError("train.run_steps must be null or > 0.")
        if self.cfg.batch_size <= 0:
            raise ValueError("train.batch_size must be > 0.")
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
        if not 0 <= self.cfg.validation_split < 1:
            raise ValueError("train.validation_split must be in the range [0, 1).")
        if self.cfg.eval_every_steps <= 0:
            raise ValueError("train.eval_every_steps must be > 0.")
        if self.cfg.eval_batches is not None and self.cfg.eval_batches <= 0:
            raise ValueError("train.eval_batches must be null or > 0.")
        if self.cfg.num_workers < 0:
            raise ValueError("train.num_workers must be >= 0.")
        if self.cfg.num_workers > 0 and self.cfg.prefetch_factor <= 0:
            raise ValueError("train.prefetch_factor must be > 0 when workers are enabled.")
        if self.cfg.log_interval <= 0:
            raise ValueError("train.log_interval must be > 0.")
        if self.cfg.save_every_steps <= 0:
            raise ValueError("train.save_every_steps must be > 0.")
        if self.cfg.checkpoint_path and self.cfg.best_checkpoint_path:
            if os.path.abspath(self.cfg.checkpoint_path) == os.path.abspath(
                self.cfg.best_checkpoint_path
            ):
                raise ValueError("Latest and best checkpoint paths must be different.")

    def _seed_fresh_process(self):
        """Seed a new run; a checkpoint replaces this state on resume."""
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
        parameters = [p for p in self.raw_model.parameters() if p.requires_grad]
        decay = [p for p in parameters if p.dim() >= 2]
        no_decay = [p for p in parameters if p.dim() < 2]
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
        required = {
            "model",
            "optimizer",
            "state",
            "rng_states",
            "steps_per_epoch",
            "resume_contract",
        }
        missing = required.difference(checkpoint)
        if missing:
            raise ValueError(
                "Checkpoint does not contain the state needed for an exact step resume; "
                f"missing: {', '.join(sorted(missing))}."
            )

        self.raw_model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.state = TrainingState(**checkpoint["state"])
        self.resumed_steps_per_epoch = checkpoint["steps_per_epoch"]
        self.resumed_contract = checkpoint["resume_contract"]
        self._restore_rng_state(checkpoint["rng_states"])

        if self.is_master:
            print(
                f"Resumed from {resume_from} "
                f"(step {self.state.global_step:,}, epoch {self.state.epoch + 1}, "
                f"batch {self.state.step_in_epoch:,})."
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

    def _resume_contract(self, dataset, train_set):
        """Settings that would otherwise silently change a resumed update."""
        return {
            "num_tokens": dataset.corpus.num_tokens,
            "num_samples": len(dataset),
            "train_samples": len(train_set),
            "context_window": self.config.model.context_window,
            "batch_size": self.cfg.batch_size,
            "world_size": self.world_size,
            "seed": int(self.cfg.seed),
            "model": OmegaConf.to_container(self.config.model, resolve=True),
            "optimizer": {
                "learning_rate": self.cfg.learning_rate,
                "min_lr": self.cfg.min_lr,
                "weight_decay": self.cfg.weight_decay,
                "betas": list(self.cfg.betas),
                "warmup_steps": self.cfg.warmup_steps,
                "grad_clip_norm": self.cfg.grad_clip_norm,
            },
        }

    def _validate_resume_contract(self, contract):
        if self.resumed_contract is None:
            return

        mismatches = [
            f"{key}: checkpoint={self.resumed_contract.get(key)!r}, current={value!r}"
            for key, value in contract.items()
            if self.resumed_contract.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                "Cannot resume exactly because the data-ordering contract changed:\n  - "
                + "\n  - ".join(mismatches)
            )
        if self.resumed_steps_per_epoch != self.steps_per_epoch:
            raise ValueError(
                "Cannot resume exactly because steps_per_epoch changed "
                f"(checkpoint={self.resumed_steps_per_epoch}, current={self.steps_per_epoch})."
            )
        if not 0 <= self.state.step_in_epoch < self.steps_per_epoch:
            raise ValueError("Checkpoint has an invalid step_in_epoch for the current training data.")

    def save_checkpoints(self, *, latest=False, best=False):
        paths = []
        if latest and self.cfg.checkpoint_path:
            paths.append(self.cfg.checkpoint_path)
        if best and self.cfg.best_checkpoint_path:
            paths.append(self.cfg.best_checkpoint_path)
        if not paths:
            return []

        local_rng_state = self._local_rng_state()
        if self.is_distributed:
            rng_states = [None] * self.world_size
            dist.all_gather_object(rng_states, local_rng_state)
        else:
            rng_states = [local_rng_state]

        checkpoint = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "state": asdict(self.state),
            "steps_per_epoch": self.steps_per_epoch,
            "resume_contract": self.resume_contract,
            "rng_states": rng_states,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }
        if self.is_master:
            for path in paths:
                directory = os.path.dirname(path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                temporary_path = path + ".tmp"
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, path)
        return paths

    # ------------------------------------------------------------------ #
    # Optimization
    # ------------------------------------------------------------------ #
    def _configure_cooldown(self):
        requested_steps = self.cfg.cooldown_steps
        if requested_steps is None:
            if self.state.cooldown_start is not None:
                raise ValueError(
                    "The resumed checkpoint is already cooling down; "
                    "keep train.cooldown_steps unchanged."
                )
            return

        if self.state.cooldown_start is None:
            self.state.cooldown_start = max(
                self.state.global_step,
                self.cfg.warmup_steps,
            )
            self.state.cooldown_steps = int(requested_steps)
        elif self.state.cooldown_steps != requested_steps:
            raise ValueError("train.cooldown_steps cannot change after a cooldown has started.")

    def get_learning_rate(self, step):
        """Warm up, hold the peak rate, then optionally cosine-cool down."""
        if step < self.cfg.warmup_steps:
            return self.cfg.learning_rate * (step + 1) / max(1, self.cfg.warmup_steps)
        if self.state.cooldown_start is None or step < self.state.cooldown_start:
            return self.cfg.learning_rate

        progress = min(
            1.0,
            (step - self.state.cooldown_start) / self.state.cooldown_steps,
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr + (self.cfg.learning_rate - self.cfg.min_lr) * cosine

    @staticmethod
    def _format_learning_rate(learning_rate):
        return f"{learning_rate:.2e}".replace("e-0", "e-").replace("e+0", "e+")

    def train_step(self, x, y):
        learning_rate = self.get_learning_rate(self.state.global_step)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
        )
        loss.backward()

        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(
                self.raw_model.parameters(),
                max_norm=self.cfg.grad_clip_norm,
                error_if_nonfinite=True,
            )
        self.optimizer.step()
        return loss.detach(), learning_rate

    # ------------------------------------------------------------------ #
    # Data and evaluation
    # ------------------------------------------------------------------ #
    def make_train_loader(self, dataset, *, epoch=None, start_batch=None):
        epoch = self.state.epoch if epoch is None else epoch
        start_batch = self.state.step_in_epoch if start_batch is None else start_batch

        if self.is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                seed=int(self.cfg.seed),
                drop_last=True,
            )
            sampler.set_epoch(epoch)
        else:
            generator = torch.Generator()
            generator.manual_seed(int(self.cfg.seed) + epoch)
            sampler = RandomSampler(dataset, generator=generator)

        batch_sampler = ResumableBatchSampler(
            sampler,
            batch_size=self.cfg.batch_size,
            start_batch=start_batch,
        )
        worker_kwargs = {}
        if self.cfg.num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": self.cfg.prefetch_factor,
                "persistent_workers": True,
            }
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            **worker_kwargs,
        )

    def make_validation_loader(self, dataset):
        if self.is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=False,
                drop_last=True,
            )
        else:
            sampler = SequentialSampler(dataset)

        worker_kwargs = {}
        if self.cfg.num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": self.cfg.prefetch_factor,
                "persistent_workers": True,
            }
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            drop_last=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            **worker_kwargs,
        )

    @torch.inference_mode()
    def evaluate(self):
        """Return token-weighted validation loss, averaged across all ranks."""
        self.model.eval()
        totals = torch.zeros(2, device=self.device, dtype=torch.float64)
        max_batches = self.cfg.eval_batches
        total_batches = (
            len(self.val_loader)
            if max_batches is None
            else min(max_batches, len(self.val_loader))
        )
        progress_bar = None
        if self.is_master:
            progress_bar = tqdm(
                total=total_batches,
                desc="Validate",
                unit="batch",
                dynamic_ncols=True,
                mininterval=0.5,
                smoothing=0.1,
                colour="blue",
                leave=False,
                position=1,
            )

        try:
            for batch_index, (x, y) in enumerate(self.val_loader):
                if batch_index == total_batches:
                    break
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
                if progress_bar is not None:
                    progress_bar.update(1)

            if self.is_distributed:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            if totals[1].item() == 0:
                raise RuntimeError("Validation loader produced no tokens.")
            return (totals[0] / totals[1]).item()
        finally:
            if progress_bar is not None:
                progress_bar.close()
            self.model.train()

    def run_validation(self):
        val_loss = self.evaluate()
        improved = val_loss < self.state.best_val_loss
        self.state.last_eval_step = self.state.global_step
        if improved:
            self.state.best_val_loss = val_loss

        if self.is_master:
            message = (
                f"Step {self.state.global_step:,} · val_loss={val_loss:.4f} · "
                f"perplexity={math.exp(min(val_loss, 20)):.2f}"
            )
            if improved:
                message += " · best"
            print(message)
        return improved

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def run(self):
        dataset = CausalLMDataset(
            path=self.cfg.dataset_path,
            context_window=self.config.model.context_window,
        )
        num_val = int(len(dataset) * self.cfg.validation_split)
        if self.cfg.validation_split and num_val == 0:
            raise ValueError(
                "Validation split is empty; increase validation_split or use more data."
            )

        train_set = Subset(dataset, range(0, len(dataset) - num_val))
        val_set = Subset(dataset, range(len(dataset) - num_val, len(dataset))) if num_val else None
        self.steps_per_epoch = len(self.make_train_loader(train_set, epoch=0, start_batch=0))
        if self.steps_per_epoch == 0:
            raise ValueError(
                "Training loader has no complete batches; lower batch_size or use more data."
            )

        self.val_loader = self.make_validation_loader(val_set) if val_set else None
        if self.val_loader is not None and len(self.val_loader) == 0:
            if self.is_master:
                print("Validation split is too small for the number of DDP ranks; disabling validation.")
            self.val_loader = None

        self.resume_contract = self._resume_contract(dataset, train_set)
        self._validate_resume_contract(self.resume_contract)
        self._configure_cooldown()

        if self.state.global_step >= self.cfg.total_steps:
            if self.is_master:
                print(
                    f"Training is already complete at step {self.state.global_step:,}/"
                    f"{self.cfg.total_steps:,}."
                )
            return

        if self.cfg.run_steps is None:
            run_end_step = self.cfg.total_steps
        else:
            run_end_step = min(
                self.state.global_step + self.cfg.run_steps,
                self.cfg.total_steps,
            )

        if self.is_master:
            tokens_per_step = (self.cfg.batch_size * self.world_size * self.config.model.context_window)
            print(
                f"Training steps {self.state.global_step + 1:,}–{run_end_step:,} of "
                f"{self.cfg.total_steps:,} ({tokens_per_step:,} tokens/step, "
                f"{self.steps_per_epoch:,} steps/epoch)."
            )
            if self.val_loader is not None:
                scope = (
                    "all validation batches"
                    if self.cfg.eval_batches is None
                    else f"up to {self.cfg.eval_batches:,} validation batches"
                )
                print(f"Validation: every {self.cfg.eval_every_steps:,} steps, {scope}.")
            if self.state.cooldown_start is not None:
                print(
                    f"Cooldown: step {self.state.cooldown_start:,} → "
                    f"{self.state.cooldown_start + self.state.cooldown_steps:,}."
                )

        while self.state.global_step < run_end_step:
            train_loader = self.make_train_loader(train_set)
            progress_bar = None
            if self.is_master:
                progress_bar = tqdm(
                    total=self.steps_per_epoch,
                    initial=self.state.step_in_epoch,
                    desc=f"E{self.state.epoch + 1}",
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

            try:
                for x, y in train_loader:
                    loss, learning_rate = self.train_step(
                        x.to(self.device, non_blocking=True),
                        y.to(self.device, non_blocking=True),
                    )
                    self.state.global_step += 1
                    self.state.step_in_epoch += 1
                    epoch_finished = self.state.step_in_epoch == self.steps_per_epoch
                    if epoch_finished:
                        self.state.epoch += 1
                        self.state.step_in_epoch = 0

                    if progress_bar is not None:
                        progress_bar.update(1)
                        if self.state.global_step % self.cfg.log_interval == 0:
                            progress_bar.set_postfix_str(
                                f"steps: {self.state.global_step:,}/{self.cfg.total_steps:,} "
                                f"lr={self._format_learning_rate(learning_rate)} "
                                f"loss={loss.item():.4f}"
                            )

                    should_evaluate = (
                        self.val_loader is not None
                        and self.state.global_step != self.state.last_eval_step
                        and (
                            self.state.global_step % self.cfg.eval_every_steps == 0
                            or self.state.global_step == self.cfg.total_steps
                        )
                    )
                    improved = self.run_validation() if should_evaluate else False
                    should_save = (
                        self.state.global_step % self.cfg.save_every_steps == 0
                        or self.state.global_step == run_end_step
                        or self.state.global_step == self.cfg.total_steps
                    )
                    saved_paths = self.save_checkpoints(
                        latest=should_save,
                        best=improved,
                    )
                    if self.is_master:
                        for path in saved_paths:
                            print(f"Saved checkpoint to {path}")

                    if self.state.global_step == run_end_step or epoch_finished:
                        break
            finally:
                if progress_bar is not None:
                    progress_bar.close()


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
