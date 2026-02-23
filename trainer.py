"""
trainer.py
----------
Training loop and data parallel gradient sync.

DP gradient sync is the same AllReduce as vanilla DDP,
scoped to the dp_group so it only syncs ranks that hold
the same pipeline stage and TP slice.
"""

import time
import torch
import torch.distributed as dist

from config         import Config
from process_groups import ProcessGroups
from model          import MegatronGPT


def sync_dp_gradients(model: MegatronGPT, pg: ProcessGroups):
    """
    AllReduce gradients across DP replicas, then average.
    Identical to what torch DDP does — scoped to the DP process group.
    """
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=pg.dp_group)
            p.grad.div_(pg.dp_size)


def make_batch(cfg: Config, device: torch.device):
    """Random token batch. Swap in a real DataLoader + DistributedSampler for real training."""
    x = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), device=device)
    y = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), device=device)
    return x, y


class Trainer:
    def __init__(self, model: MegatronGPT, cfg: Config, pg: ProcessGroups,
                 rank: int, device: torch.device):
        self.model  = model
        self.cfg    = cfg
        self.pg     = pg
        self.rank   = rank
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def train(self):
        cfg, model = self.cfg, self.model

        if self.rank == 0:
            print(f"  Training | iters={cfg.max_iters} "
                  f"batch/rank={cfg.batch_size} "
                  f"effective_batch={cfg.batch_size * self.pg.dp_size}\n")

        t0 = time.time()

        for step in range(cfg.max_iters):
            x, y = make_batch(cfg, self.device)

            self.optimizer.zero_grad(set_to_none=True)

            # Forward through pipeline (returns loss only on last PP stage)
            loss = model.forward_backward(x, y)

            # Sync DP gradients across replicas (like DDP AllReduce)
            sync_dp_gradients(model, self.pg)

            self.optimizer.step()

            if self.rank == 0 and step % 20 == 0:
                loss_val = loss.item() if loss is not None else float("nan")
                tok_s = (step + 1) * cfg.batch_size * cfg.block_size \
                        * self.pg.dp_size / (time.time() - t0)
                print(f"  step {step:4d} | loss {loss_val:.4f} | {tok_s/1e3:.1f}K tok/s")
