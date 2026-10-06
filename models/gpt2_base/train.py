import os

import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, DataLoader

from data import CausalLMDataset
from model import Model
from tokenizers import Tokenizer

from tqdm import tqdm
import hydra

class Trainer:
    def __init__(self, config):
        self.config = config

        # Distributed environment
        self.rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))

        self.is_distributed = self.world_size > 1
        self.is_master = self.rank == 0

        # Device
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.local_rank)
        else:
            self.device = torch.device("cpu")

        # Tokenizer (needed to set vocab_size)
        tokenizer = Tokenizer.from_file(self.config.tokenizer.path)
        self.config.model.vocab_size = tokenizer.get_vocab_size()

        # Model
        model = Model(config=self.config.model).to(self.device)
        model = torch.compile(model)

        if self.is_distributed:
            model = DDP(model, device_ids=[self.local_rank])

        self.model = model

        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.train.learning_rate)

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

        loader = DataLoader(dataset,
                            batch_size=self.config.train.batch_size,
                            shuffle=(sampler is None),
                            sampler=sampler,
                            num_workers=self.config.train.num_workers,
                            drop_last=True,
                            prefetch_factor=self.config.train.prefetch_factor,
                            persistent_workers=True,
                            pin_memory=torch.cuda.is_available()
                            )

        tqdm.format_interval = lambda t: f"{int(t)}s"

        for epoch in range(self.config.train.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            progress_bar = None
            if self.is_master:
                progress_bar = tqdm(total=len(loader), desc=f'Epoch {epoch + 1}/{self.config.train.epochs}',
                                    bar_format="{desc}:{percentage:3.0f}%|{bar}|  {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_inv_fmt}{postfix}]",
                                    unit='step', colour='green')

            for x, y in loader:
                loss = self.step(x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True))

                if self.is_master:
                    progress_bar.update(1)
                    progress_bar.set_postfix_str(f"loss: {loss:.4f}")

            if progress_bar is not None:
                progress_bar.close()

@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):
    world_size = int(os.getenv("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    trainer = Trainer(config)
    trainer.run()

    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()