"""
train.py — Megatron-style 3D parallel training entrypoint
----------------------------------------------------------
Run:
  torchrun --nproc_per_node=8 train.py --tp 2 --pp 2 --dp 2
  torchrun --nproc_per_node=4 train.py --tp 2 --pp 2 --dp 1
  torchrun --nproc_per_node=2 train.py --tp 2 --pp 1 --dp 1 --cpu

world_size must equal tp * pp * dp.
"""

import os, argparse
import torch
import torch.distributed as dist

from config         import Config
from process_groups import ProcessGroups
from model          import MegatronGPT
from trainer        import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp",  type=int, default=2, help="tensor parallel degree")
    parser.add_argument("--pp",  type=int, default=2, help="pipeline parallel degree")
    parser.add_argument("--dp",  type=int, default=2, help="data parallel degree")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rank       = int(os.environ.get("RANK",       0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", args.tp * args.pp * args.dp))

    use_cpu = args.cpu or not torch.cuda.is_available()
    backend = "gloo" if use_cpu else "nccl"
    device  = torch.device("cpu" if use_cpu else f"cuda:{local_rank}")

    dist.init_process_group(backend=backend)
    if not use_cpu:
        torch.cuda.set_device(device)

    cfg = Config()
    pg  = ProcessGroups(tp=args.tp, pp=args.pp, dp=args.dp)
    pg.log(rank)

    model   = MegatronGPT(cfg, pg, device)
    trainer = Trainer(model, cfg, pg, rank, device)
    trainer.train()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
