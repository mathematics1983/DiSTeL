"""DLinear (Zeng et al., 2022): moving-average trend/seasonal decomposition, additive recombination."""

import torch.nn as nn

from .decomposition import MovingAvgDecompose, make_linear_bank, apply_linear_bank


class DLinear(nn.Module):
    """Original DLinear: moving-average trend/seasonal split, additive recombination."""

    def __init__(self, seq_len, pred_len, channels, kernel_size=25, individual=False):
        super().__init__()
        self.decompose = MovingAvgDecompose(kernel_size)
        self.individual = individual
        self.lin_trend = make_linear_bank(seq_len, pred_len, channels, individual)
        self.lin_seasonal = make_linear_bank(seq_len, pred_len, channels, individual)

    def forward(self, x):
        trend, seasonal = self.decompose(x)
        t_hat = apply_linear_bank(self.lin_trend, trend, self.individual)
        s_hat = apply_linear_bank(self.lin_seasonal, seasonal, self.individual)
        return t_hat + s_hat
