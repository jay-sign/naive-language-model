from contextlib import nullcontext
import math
import os

import hydra
from omegaconf import OmegaConf
from tokenizers import Tokenizer
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from data import CausalLMDataset
from model import Model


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
        self.start_epoch = 0
        self.best_val_loss = float("inf")

        checkpoint = None
        if resume_from:
            if not os.path.exists(resume_from):
                raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")
            checkpoint = torch.load(resume_from, map_location=self.device, weights_only=True)

            state_dict = checkpoint.get("state") if isinstance(checkpoint.get("state"), dict) else checkpoint
            reset_step = getattr(self.cfg, "reset_step", False)
            self.global_step = 0 if reset_step else state_dict.get("global_step", 0)
            self.start_epoch = 0 if reset_step else state_dict.get("epoch", 0)
            self.best_val_loss = float("inf") if reset_step else state_dict.get("best_val_loss", float("inf"))

        # Model
        model = Model(config=self.config.model).to(self.device)

        if checkpoint is not None and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])

        # Keep unwrapped reference for clean checkpoints (no DDP / compile prefixes)
        self.raw_model = model

        # Compile before DDP (recommended by PyTorch)
        if hasattr(torch, "compile"):
            model = torch.compile(model)

        if self.is_distributed:
            model = DDP(model, device_ids=[self.local_rank])

        self.model = model

        # Optimizer (gradient decay removed as requested)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=0.0,
        )

        if checkpoint is not None and "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
                if self.is_master:
                    print(
                        f"Resumed weights & optimizer from {resume_from} "
                        f"(step {self.global_step:,}, epoch {self.start_epoch + 1})"
                    )
            except (ValueError, KeyError) as e:
                if self.is_master:
                    print(
                        f"Resumed model weights from {resume_from}, but optimizer state structure differed ({e}). "
                        f"Continuing with fresh optimizer from step {self.global_step:,}."
                    )
            del checkpoint

        # ------------------------------------------------------------------ #
        # Gradient Accumulation: calculate micro-steps for ~0.5M tokens/step
        # ------------------------------------------------------------------ #
        context_window = self.config.model.context_window
        tokens_per_microbatch = self.cfg.batch_size * self.world_size * context_window

        grad_accum_steps = getattr(self.cfg, "grad_accum_steps", None)
        if grad_accum_steps is None:
            target_tokens = getattr(self.cfg, "target_tokens_per_step", 500_000)
            grad_accum_steps = max(1, round(target_tokens / tokens_per_microbatch))

        self.grad_accum_steps = int(grad_accum_steps)
        self.tokens_per_step = tokens_per_microbatch * self.grad_accum_steps

        if self.is_master:
            print(
                f"\n[Batch Budget] Gradient Accumulation: {self.grad_accum_steps} micro-steps\n"
                f"  - Micro-batch: {self.cfg.batch_size} seqs/GPU ({tokens_per_microbatch:,} tokens across {self.world_size} GPU(s))\n"
                f"  - Effective batch: {self.tokens_per_step:,} tokens/optimizer step ({self.tokens_per_step / 1e6:.2f}M tokens)\n"
            )

    def get_lr(self, step, total_steps):
        """Cosine annealing schedule with linear warmup."""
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

    @torch.no_grad()
    def evaluate(self, val_loader):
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
            preds = self.model(x)
            loss = self.loss_fn(preds.reshape(B * T, preds.shape[-1]), y.view(B * T))
            tokens = y.numel()
            total_loss += loss.detach() * tokens
            total_tokens += tokens

        if self.is_distributed:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)

        self.model.train()
        return (total_loss / total_tokens.clamp(min=1)).item()

    def save_checkpoint(self, global_step, epoch, path):
        """Save clean checkpoint atomically from rank 0."""
        if not path or not self.is_master:
            return

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        state = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }
        tmp_path = path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)

    def run(self):
        dataset = CausalLMDataset(
            path=self.cfg.dataset_path,
            context_window=self.config.model.context_window,
        )

        # Train / Validation Split
        val_split = getattr(self.cfg, "validation_split", 0.05)
        num_val = int(len(dataset) * val_split) if val_split else 0
        train_set = Subset(dataset, range(0, len(dataset) - num_val))
        val_set = Subset(dataset, range(len(dataset) - num_val, len(dataset))) if num_val > 0 else None

        train_sampler = (
            DistributedSampler(
                train_set,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=True,
            )
            if self.is_distributed
            else None
        )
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

        train_loader = DataLoader(
            train_set,
            batch_size=self.cfg.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            **worker_kwargs,
        )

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

        # Step-based budget (total optimizer updates)
        total_steps = getattr(self.cfg, "total_steps", None)
        steps_per_epoch = max(1, len(train_loader) // self.grad_accum_steps)
        if total_steps is None:
            epochs = getattr(self.cfg, "epochs", 1)
            total_steps = steps_per_epoch * epochs
        else:
            epochs = math.ceil(total_steps / steps_per_epoch)

        if self.global_step >= total_steps:
            if self.is_master:
                print(
                    f"Notice: Checkpoint has already reached step {self.global_step:,}/{total_steps:,}. "
                    f"To train further, specify a higher step count (e.g. train.total_steps={self.global_step + 1000})."
                )
            return

        eval_every = getattr(self.cfg, "eval_every_steps", 100)
        save_every = getattr(self.cfg, "save_every_steps", 250)

        progress_bar = None
        if self.is_master:
            progress_bar = tqdm(
                total=total_steps,
                initial=self.global_step,
                desc=f"Epoch {self.start_epoch + 1}",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_inv_fmt}{postfix}]",
                unit="step",
                colour="green",
                dynamic_ncols=True,
            )

        epoch = self.start_epoch
        micro_step = 0
        accum_loss = 0.0

        self.optimizer.zero_grad(set_to_none=True)

        while self.global_step < total_steps:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            if self.is_master and progress_bar is not None:
                progress_bar.set_description_str(f"Epoch {epoch + 1}")

            for x, y in train_loader:
                if self.global_step >= total_steps:
                    break

                B, T = x.shape

                # DDP optimization: skip gradient sync over NCCL during intermediate micro-steps
                is_accumulating = (micro_step + 1) % self.grad_accum_steps != 0
                sync_context = self.model.no_sync() if (self.is_distributed and is_accumulating) else nullcontext()

                with sync_context:
                    preds = self.model(x.to(self.device, non_blocking=True))
                    loss = self.loss_fn(
                        preds.reshape(B * T, preds.shape[-1]),
                        y.to(self.device, non_blocking=True).view(B * T),
                    )
                    # Scale loss so accumulated gradients equal true average
                    (loss / self.grad_accum_steps).backward()

                accum_loss += loss.item() / self.grad_accum_steps
                micro_step += 1

                # Step optimizer when full 0.5M tokens are accumulated
                if micro_step % self.grad_accum_steps == 0:
                    lr = self.get_lr(self.global_step, total_steps)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = lr

                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    if self.is_master and progress_bar is not None:
                        progress_bar.update(1)
                        progress_bar.set_postfix_str(f"loss: {accum_loss:.4f}")

                    # Periodic evaluation
                    if val_loader is not None and (
                        self.global_step % eval_every == 0 or self.global_step == total_steps
                    ):
                        val_loss = self.evaluate(val_loader)
                        if self.is_master:
                            ppl = math.exp(min(val_loss, 20))
                            print(
                                f"\nStep {self.global_step:,} (epoch {epoch + 1}): "
                                f"val_loss = {val_loss:.4f}, perplexity = {ppl:.2f}"
                            )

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

                    accum_loss = 0.0

            epoch += 1

        if progress_bar is not None:
            progress_bar.close()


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
