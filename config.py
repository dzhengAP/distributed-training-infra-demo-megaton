from dataclasses import dataclass


@dataclass
class Config:
    # Model
    vocab_size:  int = 65
    block_size:  int = 64
    hidden:      int = 128
    n_head:      int = 4
    n_layer:     int = 4    # must be divisible by pp_size

    # Training
    batch_size:  int   = 16    # per DP rank
    max_iters:   int   = 100
    lr:          float = 3e-4
