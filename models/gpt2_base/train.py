import math
import os

import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, DataLoader, Subset

from data import CausalLMDataset
from model import Model
from tokenizers import Tokenizer

from omegaconf import OmegaConf
from tqdm import tqdm
import hydra

class Trainer:
    def __init__(self, config, device):
        self.config = config

        # Distributed environment
        self.rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))

        self.is_distributed = dist.is_initialized()
        self.is_master = self.rank == 0
        self.device = device

        # Validate required paths
        for key, path in [("tokenizer.path", self.config.tokenizer.path),
                          ("train.dataset_path", self.config.train.dataset_path)]:
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Missing or invalid '{key}': {path}")

        # Tokenizer (needed to set vocab_size)
        tokenizer = Tokenizer.from_file(self.config.tokenizer.path)
        self.config.model.vocab_size = tokenizer.get_vocab_size()

        # Checkpointing
        self.checkpoint_path = self.config.train.checkpoint_path
        self.best_checkpoint_path = self.config.train.best_checkpoint_path
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.val_loader = None

        # Model
        model = Model(config=self.config.model).to(self.device)
        self.raw_model = model

        # The optimizer owns the same parameter objects as raw_model, before
        # DDP and torch.compile wrap it.
        self.optimizer = torch.optim.AdamW(
            self.raw_model.parameters(),
            lr=config.train.learning_rate,
        )

        # Restore before DDP so its initial parameter broadcast distributes the
        # restored weights to every rank.
        self._resume_training()

        if self.is_distributed:
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )

        model = torch.compile(model)

        self.model = model

    def _resume_training(self):
        """Restore model, optimizer, and epoch state when resume_from is set."""
        resume_from = self.config.train.resume_from
        if not resume_from:
            return

        if not os.path.exists(resume_from):
            raise FileNotFoundError(
                f"Checkpoint to resume from not found: {resume_from}"
            )

        checkpoint = torch.load(
            resume_from,
            map_location=self.device,
            weights_only=True,
        )
        self.raw_model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        if self.is_master:
            print(
                f"Resumed from {resume_from} "
                f"(finished epoch {self.start_epoch})"
            )

    def save_checkpoint(self, path, epoch):
        """Save model + optimizer state from rank 0 only."""
        if not path or not self.is_master:
            return

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        state = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }

        # Write to a temp file then rename, so an interrupted save never
        # corrupts the previous checkpoint.
        tmp_path = path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)

    def loss_fn(self, preds, labels):
        return nn.functional.cross_entropy(preds, labels)

    def make_loader(self, dataset, *, shuffle, drop_last):
        """Build a train or validation loader with DDP-safe sampling."""
        sampler = None
        if self.is_distributed:
            # Do not pad the validation set with duplicate samples. At most
            # world_size - 1 samples are omitted when its size is uneven.
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=shuffle,
                drop_last=True,
            )

        num_workers = self.config.train.num_workers
        worker_kwargs = {}
        if num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": self.config.train.prefetch_factor,
                "persistent_workers": True,
            }

        return DataLoader(
            dataset,
            batch_size=self.config.train.batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            drop_last=drop_last,
            pin_memory=True,
            **worker_kwargs,
        )

    def step(self, x, y):

        B, T = x.shape

        self.optimizer.zero_grad(set_to_none=True)

        # Forward
        preds = self.model(x)


        preds = preds.reshape(B * T, preds.shape[-1]) # [B, T, V] → [B*T, V]
        labels = y.view(B * T) # [B, T] → [B*T]

        # Loss
        loss = self.loss_fn(preds, labels)

        # Backward
        loss.backward()

        # Update
        self.optimizer.step()

        return loss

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

                # Sum per-token NLL first, then divide once. This keeps a
                # smaller final batch from receiving disproportionate weight.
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
        """Evaluate at an epoch boundary and save a new best checkpoint."""
        val_loss = self.evaluate()
        improved = val_loss < self.best_val_loss

        if improved:
            self.best_val_loss = val_loss
            self.save_checkpoint(self.best_checkpoint_path, epoch)

        if self.is_master:
            message = (
                f"Validation loss: {val_loss:.4f} "
                f"(perplexity: {math.exp(min(val_loss, 20)):.2f})"
            )
            if improved:
                message += "  * new best"
            print(message)

    def run(self):
        dataset = CausalLMDataset(path=self.config.train.dataset_path,
                                  context_window=self.config.model.context_window)
        val_fraction = self.config.train.val_fraction
        if not 0 <= val_fraction < 1:
            raise ValueError("val_fraction must be in the range [0, 1).")

        num_val = int(len(dataset) * val_fraction)
        if val_fraction and num_val == 0:
            raise ValueError("Validation split is empty; increase val_fraction or use more data.")

        train_set = Subset(dataset, range(0, len(dataset) - num_val))
        val_set = Subset(dataset, range(len(dataset) - num_val, len(dataset))) if num_val else None
        loader = self.make_loader(train_set, shuffle=True, drop_last=True)
        self.val_loader = (
            self.make_loader(val_set, shuffle=False, drop_last=False)
            if val_set is not None else None
        )

        if len(loader) == 0:
            raise ValueError("Training loader has no complete batches; lower batch_size or use more data.")
        if self.val_loader is not None and len(self.val_loader) == 0:
            if self.is_master:
                print("Validation split is too small for the number of DDP ranks; skipping validation.")
            self.val_loader = None

        tqdm.format_interval = lambda t: f"{int(t)}s"

        for epoch in range(self.start_epoch, self.config.train.epochs):
            if isinstance(loader.sampler, DistributedSampler):
                loader.sampler.set_epoch(epoch)

            progress_bar = None
            if self.is_master:
                progress_bar = tqdm(total=len(loader), desc=f'Epoch {epoch + 1}/{self.config.train.epochs}',
                                    bar_format="{desc}:{percentage:3.0f}%|{bar}|  {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_inv_fmt}{postfix}]",
                                    unit='step', colour='green')

            for step_in_epoch, (x, y) in enumerate(loader):
                loss = self.step(x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True))

                if self.is_master:
                    progress_bar.update(1)
                    # Converting a CUDA tensor to a Python value synchronizes the
                    # device, so do it only at the configured logging interval.
                    if ((step_in_epoch + 1) % self.config.train.log_interval == 0
                            or step_in_epoch + 1 == len(loader)):
                        progress_bar.set_postfix_str(f"loss: {loss.item():.4f}")

            if progress_bar is not None:
                progress_bar.close()

            # Evaluate and checkpoint only after a completed epoch, so every
            # saved checkpoint resumes at a well-defined data boundary.
            if self.val_loader is not None:
                self.run_validation(epoch)

            # Save after every epoch (overwrites the previous checkpoint).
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
    # Set the device before NCCL creates the process group.
    torch.cuda.set_device(device)

    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device)

    try:
        trainer = Trainer(config, device)
        trainer.run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

if __name__ == "__main__":
    main()
