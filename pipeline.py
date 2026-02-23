"""
pipeline.py
-----------
Pipeline parallelism: splits transformer layers into sequential stages.
Each stage runs on a different set of GPUs and passes activations forward.

Forward:   stage 0 → [send] → stage 1 → [send] → ... → last stage (loss)
Backward:  gradients flow in reverse automatically via autograd

Schedule: this demo uses GPipe (full forward, then full backward).
Production Megatron uses 1F1B (one-forward-one-backward) interleaving
to keep all stages busy and reduce peak activation memory.
"""

import torch
import torch.nn as nn
import torch.distributed as dist

from process_groups import ProcessGroups


class PipelineStage(nn.Module):
    """
    One stage in the pipeline: owns a contiguous slice of transformer blocks.

    Activation flow:
      - First stage:   compute from embeddings, send activations forward
      - Middle stages: recv activations, run layers, send activations forward
      - Last stage:    recv activations, run layers, compute loss
    """
    def __init__(self, layers: nn.ModuleList, pg: ProcessGroups,
                 hidden: int, device: torch.device):
        super().__init__()
        self.layers = layers
        self.pg     = pg
        self.hidden = hidden
        self.device = device

        rank = dist.get_rank()
        # Pipeline neighbors are exactly tp_size ranks apart
        # (each pipeline "column" has tp_size ranks sharing the same stage)
        self.next_rank = rank + pg.tp_size if not pg.is_last_stage  else None
        self.prev_rank = rank - pg.tp_size if not pg.is_first_stage else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def recv_activations(self, shape: tuple) -> torch.Tensor:
        """Block until activations arrive from the previous stage."""
        buf = torch.zeros(*shape, device=self.device)
        dist.recv(buf, src=self.prev_rank)
        return buf

    def send_activations(self, x: torch.Tensor):
        """Send activations to the next stage (blocks until recv'd)."""
        dist.send(x.contiguous(), dst=self.next_rank)
