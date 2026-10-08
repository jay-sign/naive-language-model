import os

import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, DataLoader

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
        resume_from = self.config.train.resume_from
        self.start_epoch = 0

        checkpoint = None
        if resume_from:
            if not os.path.exists(resume_from):
                raise FileNotFoundError(f"Checkpoint to resume from not found: {resume_from}")
            checkpoint = torch.load(resume_from, map_location=self.device, weights_only=True)

        # Model
        model = Model(config=self.config.model).to(self.device)

        # Load weights before wrapping so DDP broadcasts the restored weights.
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"])

        # Unwrapped model: used for saving so state_dict keys stay clean
        # (no 'module.' from DDP or '_orig_mod.' from torch.compile).
        self.raw_model = model

        if self.is_distributed:
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )

        model = torch.compile(model)

        self.model = model

        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.train.learning_rate)

        if checkpoint is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.start_epoch = checkpoint["epoch"] + 1
            if self.is_master:
                print(f"Resumed from {resume_from} (finished epoch {checkpoint['epoch'] + 1})")
            del checkpoint

    def save_checkpoint(self, epoch):
        """Save model + optimizer state from rank 0 only."""
        if not self.checkpoint_path or not self.is_master:
            return

        directory = os.path.dirname(self.checkpoint_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        state = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }

        # Write to a temp file then rename, so an interrupted save never
        # corrupts the previous checkpoint.
        tmp_path = self.checkpoint_path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, self.checkpoint_path)

    def loss_fn(self, preds, labels):
        return nn.functional.cross_entropy(preds, labels)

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

    def run(self):
        dataset = CausalLMDataset(path=self.config.train.dataset_path,
                                  context_window=self.config.model.context_window)
        sampler = None

        if self.is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=True
            )

        num_workers = self.config.train.num_workers
        worker_kwargs = {}
        if num_workers > 0:
            worker_kwargs = {
                "prefetch_factor": self.config.train.prefetch_factor,
                "persistent_workers": True,
            }

        loader = DataLoader(
            dataset,
            batch_size=self.config.train.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=True,
            **worker_kwargs,
        )

        tqdm.format_interval = lambda t: f"{int(t)}s"

        for epoch in range(self.start_epoch, self.config.train.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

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

            # Save after every epoch (overwrites the previous checkpoint)
            self.save_checkpoint(epoch)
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
