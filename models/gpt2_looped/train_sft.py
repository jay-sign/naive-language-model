"""SFT version of train.py: same trainer, but reads SFTDataset (loss only on answer tokens).
Launch exactly like train.py."""

import math
import os
from contextlib import nullcontext
from itertools import islice

import hydra
from omegaconf import OmegaConf
from tokenizers import Tokenizer
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, Sampler, Subset
from tqdm import tqdm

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


class Trainer:
    def __init__(self, config, device=None):
        self.config = config
        self.cfg = config.train

        # Distributed environment
        self.rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))
        self.is_distributed = self.world_size > 1
        self.is_master = self.rank == 0

        # Device
        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.local_rank)
        else:
            self.device = torch.device("cpu")

        # Gradient accumulation: global_step counts OPTIMIZER steps, so total_steps, the lr
        # schedule, eval_every_steps and save_every_steps keep their meaning. Sequences per
        # optimizer step = batch_size x world_size x grad_accum_steps.
        self.accum = getattr(self.cfg, "grad_accum_steps", 1)
        if self.accum < 1:
            raise ValueError(f"train.grad_accum_steps must be >= 1, got {self.accum}")
        self.micro = 0          # micro-batches done inside the current optimizer step
        self._loss_acc = None   # running mean loss of the current optimizer step
        self._pending_lr = None
        self._loops = None  # loop count of the current optimizer step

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

        checkpoint = None
        if resume_from:
            if not os.path.exists(resume_from):
                raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")
            checkpoint = torch.load(resume_from, map_location=self.device, weights_only=True)

            state_dict = checkpoint.get("state") if isinstance(checkpoint.get("state"), dict) else checkpoint
            reset_step = getattr(self.cfg, "reset_step", False)
            self.global_step = 0 if reset_step else state_dict.get("global_step", 0)
            self.best_val_loss = float("inf") if reset_step else state_dict.get("best_val_loss", float("inf"))

        # Model
        model = Model(config=self.config.model).to(self.device)

        if checkpoint is not None and "model" in checkpoint:
            model.load_weights(checkpoint["model"])
            if self.is_master:
                print(f"Resumed model weights from {resume_from} (step {self.global_step:,})")

        # Keep unwrapped reference for clean checkpoints (no DDP / compile prefixes)
        self.raw_model = model

        # Looped core: the headline validation loss (and best checkpoint) uses `eval_loops`.
        self.eval_loops = int(getattr(self.cfg, "eval_loops", None) or model.loops)
        loop_choices = getattr(self.cfg, "loop_choices", None)
        if loop_choices and not all(1 <= int(c) <= model.max_loops for c in loop_choices):
            raise ValueError(f"train.loop_choices={list(loop_choices)} must lie in [1, max_loops={model.max_loops}].")
        if loop_choices and self.is_distributed and min(int(c) for c in loop_choices) < 2:
            raise ValueError("With DDP every loop_choices entry must be >= 2 (loops=1 leaves loop_gates unused).")

        # DDP first, then compile
        self.ddp = None
        if self.is_distributed:
            model = DDP(model, device_ids=[self.local_rank])
            self.ddp = model  # kept so no_sync() can skip the all-reduce on non-final micro-batches

        model = torch.compile(model)

        self.model = model

        # Optimizer (gradient decay removed as requested)
        self.optimizer = torch.optim.AdamW(self.raw_model.optimizer_param_groups(getattr(self.cfg, "gate_lr_mult", 1.0)), lr=self.cfg.learning_rate, betas=(0.9, 0.95), fused=torch.cuda.is_available())

        reset_opt = getattr(self.cfg, "reset_optimizer", False)
        if checkpoint is not None:
            if reset_opt:
                if self.is_master:
                    print("Notice: Optimizer reset requested. Starting with fresh optimizer states.")
            elif "optimizer" in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                except (ValueError, KeyError) as e:
                    if self.is_master:
                        print(
                            f"Notice: Optimizer state structure differed ({e}). "
                            f"Starting with fresh optimizer states."
                        )
            del checkpoint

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
        one it takes the optimizer step and returns (mean loss, lr).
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
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr * param_group.get("lr_mult", 1.0)
            self.optimizer.zero_grad(set_to_none=True)

        # DDP: only all-reduce gradients on the last micro-batch of the optimizer step.
        sync_context = self.ddp.no_sync() if (self.ddp is not None and not last) else nullcontext()
        with sync_context:
            B, T = x.shape
            preds = self.model(x, loops=self._loops, bptt=getattr(self.cfg, "bptt", None))
            loss = self.loss_fn(preds.reshape(B * T, preds.shape[-1]), y.view(B * T))
            (loss / self.accum).backward()  # gradients add up in .grad

        piece = loss.detach() / self.accum
        self._loss_acc = piece if first else self._loss_acc + piece
        self.micro += 1

        if not last:
            return None

        self.optimizer.step()
        self.global_step += 1
        self.micro = 0

        return self._loss_acc.item(), self._pending_lr

    @torch.no_grad()
    def evaluate(self, val_loader, loops=None):
        """Compute token-weighted validation loss across all distributed ranks."""
        self.model.eval()
        total_loss = torch.zeros(1, device=self.device)
        total_tokens = torch.zeros(1, device=self.device)
        max_batches = getattr(self.cfg, "eval_batches", None)

        for i, (x, y) in enumerate(val_loader):
            if max_batches is not None and i >= max_batches:
                break
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            B, T = x.shape
            preds = self.model(x, loops=loops)
            loss = self.loss_fn(preds.reshape(B * T, preds.shape[-1]), y.view(B * T))
            tokens = (y != IGNORE).sum()
            total_loss += loss.detach() * tokens
            total_tokens += tokens

        if self.is_distributed:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)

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
        """Save clean checkpoint atomically from rank 0."""
        if not path or not self.is_master:
            return

        extra_state = {
            "optimizer": self.optimizer.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
        }
        self.raw_model.save_checkpoint(
            path=path,
            extra_state=extra_state,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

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
                # skip_steps counts optimizer steps; each one consumed `accum` micro-batches
                sampler=SkipSampler(sampler, skip_steps * self.accum * self.cfg.batch_size),
                num_workers=num_workers,
                drop_last=True,
                pin_memory=torch.cuda.is_available(),
                **worker_kwargs,
            )

        micro_batches_per_epoch = len(make_train_loader(0))
        steps_per_epoch = micro_batches_per_epoch // self.accum  # optimizer steps; a ragged tail is dropped
        if steps_per_epoch == 0:
            raise ValueError(
                f"Only {micro_batches_per_epoch} micro-batches per rank per epoch, fewer than "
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
                pin_memory=torch.cuda.is_available(),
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

        if self.is_master and self.accum > 1:
            print(
                f"Gradient accumulation: {self.cfg.batch_size} per rank x {self.world_size} ranks x "
                f"{self.accum} accumulation = {self.cfg.batch_size * self.world_size * self.accum} "
                f"sequences per optimizer step, {steps_per_epoch:,} steps/epoch."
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

        while self.global_step < total_steps:
            if self.is_master and progress_bar is not None:
                progress_bar.set_description_str(f"Epoch {epoch + 1}")

            # Exactly the micro-batches that make up the remaining optimizer steps of this epoch.
            epoch_batches = islice(make_train_loader(epoch, skip_steps), (steps_per_epoch - skip_steps) * self.accum)
            for x, y in epoch_batches:
                if self.global_step >= total_steps:
                    break

                out = self.train_step(
                    x.to(self.device, non_blocking=True),
                    y.to(self.device, non_blocking=True),
                    total_steps,
                )
                if out is None:  # still accumulating gradients
                    continue
                loss, lr = out

                if self.is_master and progress_bar is not None:
                    progress_bar.update(1)
                    progress_bar.set_postfix_str(f"loss: {loss:.4f}")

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

        if self.is_distributed:
            dist.barrier()


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        if local_rank < 0 or local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} does not identify an available CUDA device "
                f"(found {torch.cuda.device_count()})."
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if world_size > 1:
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            device_id=device if torch.cuda.is_available() else None,
        )

    try:
        trainer = Trainer(config, device)
        trainer.run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()