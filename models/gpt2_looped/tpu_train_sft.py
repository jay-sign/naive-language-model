"""SFT version of tpu_train.py (reads SFTDataset; loss only on answer tokens). Launch it exactly like tpu_train.py.

Original docstring:
TPU (PyTorch/XLA) version of the GPU trainer. Same config keys, same behaviour.

Run it like the GPU one, but with plain `python` (NOT torchrun). torch_xla starts
one process per TPU chip by itself (8 on a Kaggle v5e-8):

    !python tpu_train.py train=exp tokenizer.path=tokenizer.json train.dataset_path=...

`batch_size` is per chip, exactly like "per GPU" before.

Only things TPUs actually need were changed (marked "TPU:" below):
  * launch through torch_xla.launch, one process per chip
  * no DDP / torch.compile -> gradients are averaged with xm.reduce_gradients
  * learning rate fed to AdamW as a device tensor (otherwise every warmup/cosine step
    would trigger a new XLA compilation); AdamW(capturable=True) goes with it
  * data goes through MpDeviceLoader (moves batches to the TPU and cuts the XLA graph)
  * checkpoints are written with xm.save (every process must call it)
No autocast, no grad clipping, no extra config keys.
"""

import math
import os

# TPU: must happen before torch_xla is imported.
os.environ.setdefault("PJRT_DEVICE", "TPU")
if os.environ["PJRT_DEVICE"] == "TPU":
    # Kaggle's TPU image pre-sets single-process values (e.g. TPU_PROCESS_ADDRESSES=local).
    # torch_xla fills these per chip with os.environ.setdefault(), which never overrides an
    # existing value, so 8 processes would all see a 1-address topology and fail with
    # "Expected 8 worker addresses, got 1". torch_xla recreates the right per-process
    # values in every spawned child.
    for _name in ("TPU_PROCESS_ADDRESSES", "TPU_PROCESS_PORT", "TPU_VISIBLE_CHIPS"):
        os.environ.pop(_name, None)

import sys
import traceback
from itertools import islice

import hydra
from omegaconf import OmegaConf
from tokenizers import Tokenizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, Sampler, Subset
from tqdm import tqdm
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.runtime as xr

from sft_data import SFTDataset, IGNORE
from model import Model


class SkipSampler(Sampler):
    """Yields `sampler`'s indices without the first `skip` (to resume mid-epoch)."""

    def __init__(self, sampler, skip=0):
        self.sampler, self.skip = sampler, skip

    def __iter__(self):
        return islice(iter(self.sampler), self.skip, None)

    def __len__(self):
        return len(self.sampler) - self.skip


class FirstN:
    """Wrap a loader so iteration stops after `n` batches (None = all).

    Used for `eval_batches`; stopping inside the wrapper (instead of `break`-ing out of an
    MpDeviceLoader) lets the device loader shut down cleanly.
    """

    def __init__(self, loader, n):
        self.loader, self.n = loader, n

    def __iter__(self):
        return islice(iter(self.loader), self.n)

    def __len__(self):
        return len(self.loader) if self.n is None else min(self.n, len(self.loader))


def _tied_parameter_groups(model):
    """Names of parameters that share one Parameter (e.g. tied embeddings)."""
    groups = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(param), []).append(name)
    return [names for names in groups.values() if len(names) > 1]


def _retie_parameters(model, groups):
    """TPU: `.to(xla)` can silently untie shared weights; share them again."""
    for names in groups:
        source = model.get_parameter(names[0])
        for alias in names[1:]:
            module_path, _, attribute = alias.rpartition(".")
            setattr(model.get_submodule(module_path), attribute, source)


class Trainer:
    def __init__(self, config, device=None):
        self.config = config
        self.cfg = config.train

        # Distributed environment (TPU: one process per chip)
        self.rank = xr.global_ordinal()
        self.world_size = xr.world_size()
        self.is_distributed = self.world_size > 1
        self.is_master = self.rank == 0
        self.device = device if device is not None else torch_xla.device()

        # Gradient accumulation: global_step counts OPTIMIZER steps, so total_steps, the lr
        # schedule, eval_every_steps and save_every_steps keep their meaning. Sequences per
        # optimizer step = batch_size x chips x grad_accum_steps.
        self.accum = int(getattr(self.cfg, "grad_accum_steps", 1) or 1)
        if self.accum < 1:
            raise ValueError(f"train.grad_accum_steps must be >= 1, got {self.accum}")
        self.micro = 0          # micro-batches done inside the current optimizer step
        self._loss_acc = None   # running mean loss of the current optimizer step (device tensor)

        # Different dropout masks per chip (XLA's default RNG seed is the same everywhere)
        xm.set_rng_state(int(getattr(self.cfg, "seed", 0)) + self.rank)

        # Validate required paths
        for key, path in [
            ("tokenizer.path", self.config.tokenizer.path),
            ("train.dataset_path", self.cfg.dataset_path),
        ]:
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Missing or invalid '{key}': {path}")

        # Tokenizer (needed to set vocab_size)
        tokenizer = Tokenizer.from_file(self.config.tokenizer.path)
        self.config.model.vocab_size = tokenizer.get_vocab_size()

        # Checkpointing settings
        self.checkpoint_path = getattr(self.cfg, "checkpoint_path", "checkpoints/latest.pt")
        self.best_checkpoint_path = getattr(self.cfg, "best_checkpoint_path", "checkpoints/best.pt")
        resume_from = getattr(self.cfg, "resume_from", None)
        self.global_step = 0
        self.best_val_loss = float("inf")
        self._last_lr = float(self.cfg.learning_rate)
        self._loops = None  # loop count of the current optimizer step

        checkpoint = None
        if resume_from:
            if not os.path.exists(resume_from):
                raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")
            # Load on CPU (GPU checkpoints work too). mmap keeps host RAM from being
            # multiplied by the 8 TPU processes.
            checkpoint = torch.load(resume_from, map_location="cpu", weights_only=True, mmap=True)

            state_dict = checkpoint.get("state") if isinstance(checkpoint.get("state"), dict) else checkpoint
            reset_step = getattr(self.cfg, "reset_step", False)
            self.global_step = 0 if reset_step else state_dict.get("global_step", 0)
            self.best_val_loss = float("inf") if reset_step else state_dict.get("best_val_loss", float("inf"))

        # Model (built and loaded on CPU, then moved to the TPU)
        model = Model(config=self.config.model)

        if checkpoint is not None and "model" in checkpoint:
            model.load_weights(checkpoint["model"])
            if self.is_master:
                print(f"Resumed model weights from {resume_from} (step {self.global_step:,})")

        tied = _tied_parameter_groups(model)
        model = model.to(self.device)
        _retie_parameters(model, tied)

        # TPU: replaces DDP's initial broadcast - every chip starts from rank 0's weights.
        if self.is_distributed:
            xm.broadcast_master_param(model)

        # No DDP / torch.compile on TPU; keep the same attribute names.
        self.raw_model = model

        # Looped core: the headline validation loss (and best checkpoint) uses `eval_loops`.
        self.eval_loops = int(getattr(self.cfg, "eval_loops", None) or model.loops)
        loop_choices = getattr(self.cfg, "loop_choices", None)
        if loop_choices and not all(1 <= int(c) <= model.max_loops for c in loop_choices):
            raise ValueError(f"train.loop_choices={list(loop_choices)} must lie in [1, max_loops={model.max_loops}].")
        self.model = model

        # Optimizer (TPU: capturable, no fused CUDA kernel; lr is set as a tensor in train_step)
        self.optimizer = torch.optim.AdamW(
            self.raw_model.optimizer_param_groups(getattr(self.cfg, "gate_lr_mult", 1.0)),
            lr=self.cfg.learning_rate,
            betas=(0.9, 0.95),
            capturable=True,
            foreach=False,
            fused=False,
        )

        reset_opt = getattr(self.cfg, "reset_optimizer", False)
        if checkpoint is not None:
            if reset_opt:
                if self.is_master:
                    print("Notice: Optimizer reset requested. Starting with fresh optimizer states.")
            elif "optimizer" in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                    self._pin_optimizer_flags()
                except (ValueError, KeyError) as e:
                    if self.is_master:
                        print(
                            f"Notice: Optimizer state structure differed ({e}). "
                            f"Starting with fresh optimizer states."
                        )
            del checkpoint

        torch_xla.sync(wait=True)

    def _pin_optimizer_flags(self):
        """A GPU checkpoint carries fused=True / capturable=False; force the XLA-safe path."""
        for group in self.optimizer.param_groups:
            group["capturable"] = True
            group["foreach"] = False
            group["fused"] = False
        for state in self.optimizer.state.values():
            step = state.get("step")
            if torch.is_tensor(step):
                state["step"] = step.to(device=self.device, dtype=torch.float32)

    def get_lr(self, step, total_steps):
        warmup_steps = getattr(self.cfg, "warmup_steps", None)
        if warmup_steps is None:
            warmup_steps = int(getattr(self.cfg, "warmup_ratio", 0.05) * total_steps)
        if step < warmup_steps:
            return self.cfg.learning_rate * (step + 1) / max(1, warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        min_lr = getattr(self.cfg, "min_lr", self.cfg.learning_rate * 0.1)
        return min_lr + 0.5 * (self.cfg.learning_rate - min_lr) * (1.0 + math.cos(math.pi * progress))

    def loss_fn(self, preds, labels):
        return nn.functional.cross_entropy(preds, labels)

    def train_step(self, x, y, total_steps):
        """Forward + backward for ONE micro-batch.

        Returns None until `grad_accum_steps` micro-batches have been accumulated; on the last
        one it averages gradients across chips, takes the optimizer step and returns
        (mean loss tensor, lr).
        """
        first = self.micro == 0
        last = self.micro == self.accum - 1

        if first:
            lr = self.get_lr(self.global_step, total_steps)
            self._pending_lr = lr
            # Looped core: loop count for this optimizer step (same on every rank)
            self._loops = Model.pick_loops(
                getattr(self.cfg, "loop_choices", None), getattr(self.cfg, "seed", 0) + self.global_step
            )
            # TPU: a device tensor, not a Python float, so the changing lr never recompiles.
            lr_tensor = torch.tensor(lr, dtype=torch.float32, device=self.device)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr_tensor * param_group.get("lr_mult", 1.0)
            self.optimizer.zero_grad(set_to_none=True)

        B, T = x.shape
        preds = self.model(x, loops=self._loops, bptt=getattr(self.cfg, "bptt", None))
        loss = self.loss_fn(preds.reshape(B * T, preds.shape[-1]), y.reshape(B * T))

        (loss / self.accum).backward()  # gradients add up in .grad
        piece = loss.detach() / self.accum
        self._loss_acc = piece if first else self._loss_acc + piece
        self.micro += 1

        if not last:
            torch_xla.sync()  # run this micro-batch now; keeps every graph small
            return None

        if self.is_distributed:
            # TPU: mean of gradients over all chips (DDP did this). Once per optimizer step.
            xm.reduce_gradients(self.optimizer)
        self.optimizer.step()
        torch_xla.sync()  # TPU: dispatch the step (asynchronous, does not block)
        self.global_step += 1
        self.micro = 0
        self._last_lr = self._pending_lr
        return self._loss_acc, self._pending_lr

    @torch.no_grad()
    def evaluate(self, val_loader, loops=None):
        """Compute token-weighted validation loss across all TPU processes."""
        self.model.eval()
        total_loss = torch.zeros((), device=self.device)
        local_tokens = torch.zeros((), device=self.device)  # SFT: counts only unmasked labels
        max_batches = getattr(self.cfg, "eval_batches", None)

        device_loader = pl.MpDeviceLoader(FirstN(val_loader, max_batches), self.device)
        for x, y in device_loader:
            B, T = x.shape
            preds = self.model(x, loops=loops)
            loss = self.loss_fn(preds.reshape(B * T, preds.shape[-1]), y.reshape(B * T))
            tokens = (y != IGNORE).sum()
            total_loss += loss.detach() * tokens
            local_tokens = local_tokens + tokens
            torch_xla.sync()  # keep the graph small; the running sum stays on the device

        total_tokens = local_tokens
        if self.is_distributed:
            total_loss = xm.all_reduce(xm.REDUCE_SUM, total_loss)
            # DistributedSampler gives every chip the same number of equally-sized batches.
            total_tokens = xm.all_reduce(xm.REDUCE_SUM, local_tokens)

        self.model.train()
        return (total_loss / total_tokens.clamp(min=1)).item()

    def evaluate_all_loops(self, val_loader, skip=None):
        """Validation loss at every loop count -> {loops: loss}. Collective: call on ALL ranks."""
        if not getattr(self.cfg, "eval_all_loops", True) or self.raw_model.max_loops == 1:
            return {}
        return {
            n: self.evaluate(val_loader, loops=n)
            for n in range(1, self.raw_model.max_loops + 1)
            if n != skip
        }

    def save_checkpoint(self, global_step, epoch, path):
        """Save clean checkpoint atomically. TPU: EVERY process must call this."""
        if not path:
            return

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        optimizer_state = self.optimizer.state_dict()
        for group in optimizer_state["param_groups"]:
            group["lr"] = float(self._last_lr)  # a plain float, like the GPU checkpoints

        state = {
            "model": self.raw_model.clean_state_dict(self.raw_model.state_dict()),
            "optimizer": optimizer_state,
            "global_step": global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }
        tmp_path = path + ".tmp"
        # xm.save moves tensors to CPU and writes from rank 0 only.
        xm.save(state, tmp_path, master_only=True, global_master=True)
        if self.is_master:
            os.replace(tmp_path, path)
        xm.rendezvous("checkpoint_saved")

    def run(self):
        dataset = SFTDataset(
            path=self.cfg.dataset_path,
            context_window=self.config.model.context_window,
        )
        dataset.check_tokenizer(self.config.tokenizer.path)  # fail early on a tokenizer mismatch
        if self.is_master:
            print(dataset.describe())

        # Train / Validation Split
        val_split = getattr(self.cfg, "validation_split", 0.05)
        num_val = int(len(dataset) * val_split) if val_split else 0
        train_set = Subset(dataset, range(0, len(dataset) - num_val))
        val_set = Subset(dataset, range(len(dataset) - num_val, len(dataset))) if num_val > 0 else None

        val_sampler = (
            DistributedSampler(
                val_set,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=False,
                drop_last=False,
            )
            if (self.is_distributed and val_set)
            else None
        )

        num_workers = getattr(self.cfg, "num_workers", 0)
        worker_kwargs = {}
        if num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": getattr(self.cfg, "prefetch_factor", 2),
                "persistent_workers": True,
            }

        seed = getattr(self.cfg, "seed", 0)

        def make_train_loader(epoch, skip_steps=0):
            """Deterministic shuffle for this epoch, minus batches already trained on."""
            if self.is_distributed:
                sampler = DistributedSampler(
                    train_set,
                    num_replicas=self.world_size,
                    rank=self.rank,
                    shuffle=True,
                    seed=seed,
                    drop_last=True,
                )
                sampler.set_epoch(epoch)
            else:
                sampler = RandomSampler(train_set, generator=torch.Generator().manual_seed(seed + epoch))

            return DataLoader(
                train_set,
                batch_size=self.cfg.batch_size,
                sampler=SkipSampler(sampler, skip_steps * self.accum * self.cfg.batch_size),
                num_workers=num_workers,
                drop_last=True,
                pin_memory=False,  # TPU: pinned memory is CUDA-only
                **worker_kwargs,
            )

        micro_batches_per_epoch = len(make_train_loader(0))
        steps_per_epoch = micro_batches_per_epoch // self.accum  # optimizer steps; a ragged tail is dropped
        if steps_per_epoch == 0:
            raise ValueError(
                f"Only {micro_batches_per_epoch} micro-batches per chip per epoch, fewer than "
                f"grad_accum_steps={self.accum}. Lower batch_size / grad_accum_steps or use more data."
            )

        # Resume position follows from the step count: which epoch, and how far into it.
        epoch, skip_steps = divmod(self.global_step, steps_per_epoch)

        val_loader = (
            DataLoader(
                val_set,
                batch_size=self.cfg.batch_size,
                shuffle=False,
                sampler=val_sampler,
                num_workers=num_workers,
                drop_last=False,
                pin_memory=False,
                **worker_kwargs,
            )
            if val_set is not None
            else None
        )

        # Step-based training budget (supports total_steps or calculating from epochs)
        total_steps = getattr(self.cfg, "total_steps", None)
        if total_steps is None:
            epochs = getattr(self.cfg, "epochs", 1)
            total_steps = steps_per_epoch * epochs

        if self.global_step >= total_steps:
            if self.is_master:
                print(
                    f"Notice: Checkpoint has already reached step {self.global_step:,}/{total_steps:,}. "
                    f"To train further, specify a higher step count (e.g. train.total_steps={self.global_step + 1000})."
                )
            return

        eval_every = getattr(self.cfg, "eval_every_steps", 500)
        save_every = getattr(self.cfg, "save_every_steps", 1000)

        if self.is_master:
            print(
                f"Training on {self.world_size} TPU chips: {self.cfg.batch_size} per chip x {self.world_size} chips "
                f"x {self.accum} accumulation = {self.cfg.batch_size * self.world_size * self.accum} sequences "
                f"per optimizer step, {steps_per_epoch:,} steps/epoch. "
                f"The first steps are slow while XLA compiles."
            )

        progress_bar = None
        if self.is_master:
            progress_bar = tqdm(
                total=total_steps,
                initial=self.global_step,
                desc=f"Epoch {epoch + 1}",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_inv_fmt}{postfix}]",
                unit="step",
                colour="green",
                dynamic_ncols=True,
            )

        self.model.train()
        while self.global_step < total_steps:
            if self.is_master and progress_bar is not None:
                progress_bar.set_description_str(f"Epoch {epoch + 1}")

            # TPU: MpDeviceLoader moves each batch to the chip and cuts the XLA graph.
            epoch_loader = FirstN(make_train_loader(epoch, skip_steps), (steps_per_epoch - skip_steps) * self.accum)
            for x, y in pl.MpDeviceLoader(epoch_loader, self.device):
                if self.global_step >= total_steps:
                    break

                out = self.train_step(x, y, total_steps)
                if out is None:  # still accumulating gradients
                    continue
                loss, lr = out

                if self.is_master and progress_bar is not None:
                    progress_bar.update(1)
                    if self.global_step % 20 == 0 or self.global_step == 1:
                        # reading the loss waits for the TPU, so only do it now and then
                        progress_bar.set_postfix_str(f"loss: {loss.item():.4f}")

                # Periodic evaluation
                if val_loader is not None and (
                    self.global_step % eval_every == 0 or self.global_step == total_steps
                ):
                    val_loss = self.evaluate(val_loader, loops=self.eval_loops)
                    if self.is_master:
                        ppl = math.exp(min(val_loss, 20))
                        print(
                            f"\nStep {self.global_step:,} (epoch {epoch + 1}): "
                            f"val_loss = {val_loss:.4f}, perplexity = {ppl:.2f}"
                        )

                    loop_report = self.evaluate_all_loops(val_loader, skip=self.eval_loops)
                    if self.is_master and loop_report:
                        loop_report[self.eval_loops] = val_loss
                        by_loops = ", ".join(f"{n}: {loop_report[n]:.4f}" for n in sorted(loop_report))
                        gates = ", ".join(f"{g:.3f}" for g in self.raw_model.gate_summary())
                        print(f"  val_loss by loops -> {by_loops} | mean |gate| (loop 2..): {gates}")

                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint(self.global_step, epoch, path=self.best_checkpoint_path)
                        if self.is_master and self.best_checkpoint_path:
                            print(f"Saved best model to {self.best_checkpoint_path}")

                # Periodic checkpoint save
                if self.global_step % save_every == 0 or self.global_step == total_steps:
                    self.save_checkpoint(self.global_step, epoch, path=self.checkpoint_path)
                    if self.is_master and self.checkpoint_path:
                        print(f"Saved latest checkpoint to {self.checkpoint_path}")

            epoch += 1
            skip_steps = 0  # only the resumed epoch starts part-way through

        if progress_bar is not None:
            progress_bar.close()

        xm.rendezvous("training_done")


def _mp_fn(index, container, cwd):
    """Runs once in every TPU process (torch_xla passes the process index first)."""
    os.chdir(cwd)
    config = OmegaConf.create(container)
    try:
        Trainer(config, torch_xla.device()).run()
    except BaseException:
        # A process that dies leaves the others waiting; make sure the real error is printed.
        traceback.print_exc()
        sys.stderr.flush()
        raise


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):
    # TPU: do not touch an XLA device here (only allowed inside the launched function).
    container = OmegaConf.to_container(config, resolve=True)
    torch_xla.launch(_mp_fn, args=(container, os.getcwd()))


if __name__ == "__main__":
    main()