"""
model.py
--------
TransformerBlock: standard pre-norm block with tensor-parallel attention + MLP.
MegatronGPT:      partitions blocks across pipeline stages.
                  Each rank instantiates ONLY the layers it owns.

Stage 0 holds embeddings + first N/pp blocks.
Middle stages hold their N/pp blocks.
Last stage holds its N/pp blocks + LayerNorm + LM head.
"""

import torch
import torch.nn as nn

from config          import Config
from process_groups  import ProcessGroups
from tensor_parallel import TensorParallelAttention, TensorParallelMLP
from pipeline        import PipelineStage


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config, pg: ProcessGroups):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.hidden)
        self.attn = TensorParallelAttention(cfg.hidden, cfg.n_head, cfg.block_size, pg)
        self.ln2  = nn.LayerNorm(cfg.hidden)
        self.mlp  = TensorParallelMLP(cfg.hidden, pg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MegatronGPT:
    """
    Partitioned GPT. Each rank only allocates its own pipeline stage.

    forward_backward() handles the GPipe-style pipeline:
      - First stage computes embeddings, runs its blocks, sends activations
      - Middle stages recv, run blocks, send
      - Last stage recv, run blocks, compute loss
    """
    def __init__(self, cfg: Config, pg: ProcessGroups, device: torch.device):
        self.cfg    = cfg
        self.pg     = pg
        self.device = device

        assert cfg.n_layer % pg.pp_size == 0, \
            f"n_layer ({cfg.n_layer}) must be divisible by pp_size ({pg.pp_size})"
        layers_per_stage = cfg.n_layer // pg.pp_size

        local_layers = nn.ModuleList([
            TransformerBlock(cfg, pg) for _ in range(layers_per_stage)
        ])

        # Embeddings live only on the first stage
        if pg.is_first_stage:
            self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden).to(device)
            self.pos   = nn.Embedding(cfg.block_size, cfg.hidden).to(device)

        # LM head lives only on the last stage
        if pg.is_last_stage:
            self.ln_f = nn.LayerNorm(cfg.hidden).to(device)
            self.head = nn.Linear(cfg.hidden, cfg.vocab_size, bias=False).to(device)

        self.stage = PipelineStage(local_layers.to(device), pg, cfg.hidden, device)

    def parameters(self):
        """Collect all parameters owned by this rank."""
        params = list(self.stage.parameters())
        if self.pg.is_first_stage:
            params += list(self.embed.parameters()) + list(self.pos.parameters())
        if self.pg.is_last_stage:
            params += list(self.ln_f.parameters()) + list(self.head.parameters())
        return params

    def forward_backward(self, x: torch.Tensor, targets: torch.Tensor = None):
        """
        Run one GPipe forward pass through all pipeline stages.
        Returns loss tensor on the last stage, None on all other stages.
        """
        cfg  = self.cfg
        loss = None

        if self.pg.is_first_stage:
            B, T = x.shape
            h = self.embed(x) + self.pos(torch.arange(T, device=self.device))
            h = self.stage(h)
            if not self.pg.is_last_stage:
                self.stage.send_activations(h)

        elif self.pg.is_last_stage:
            shape = (x.shape[0], cfg.block_size, cfg.hidden)
            h = self.stage.recv_activations(shape)
            h.requires_grad_(True)
            h = self.stage(h)
            h = self.ln_f(h)
            logits = self.head(h)
            if targets is not None:
                loss = nn.functional.cross_entropy(
                    logits.view(-1, cfg.vocab_size), targets.view(-1)
                )

        else:
            shape = (x.shape[0], cfg.block_size, cfg.hidden)
            h = self.stage.recv_activations(shape)
            h.requires_grad_(True)
            h = self.stage(h)
            self.stage.send_activations(h)

        return loss
