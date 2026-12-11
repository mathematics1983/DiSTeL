"""DiSTeL -- Dispersion-Scaled Temporal Linear forecasting.

The look-back window is split by two decompositions -- moving average and
block-wise seasonal-trend-dispersion (STD) -- into three additive components,
each mapped to the horizon by its own linear head:

    y_hat = Linear_T(T_MA - T_last) + T_last          (branch 1: trend / level)
          + Linear_S(S) * phi(D)                      (branch 2: shape x observed scale)
          + Linear_R(R'),   R' = X - T_MA - S (*) D   (branch 3: the remainder)

with (T_MA, X - T_MA) the moving-average decomposition and (T, D, S) the block
statistics of the STD decomposition,

    T_i = mean(block i),  D_i = std(block i),  S_i = (block_i - T_i) / D_i,
    X = T + S (*) D   exactly,

so that X = T_MA + R' + S (*) D and

    R' = T - T_MA,

i.e. the residual head sees only the BLOCK-LEVEL DISCREPANCY: the gap between
the piecewise-constant block means and the moving-average trend. The detrended
window X - T reaches the forecast through branch 2 alone.

The dispersion carries NO forecasting head: phi(D) is read off the observed
window (geometric mean of the block dispersions by default), so the only
product in the model is between a PREDICTED shape and an OBSERVED scale, and
the model stays affine in its parameters. Everything is computed inside the
look-back window and trained with one loss in one pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decomposition import (MovingAvgDecompose, STDDecompose,
                            make_linear_bank, apply_linear_bank)


def _zero_init(bank, individual):
    """Zero weight and bias of a linear bank -- "contribute exactly 0 at step 0"."""
    for lin in (bank if individual else [bank]):
        nn.init.zeros_(lin.weight)
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)


def _pool_time(z, out_len):
    """Average-pool a [B, L, C] series down to `out_len` steps along time.

    A FIXED (non-learned) projection, so the model stays affine in its
    parameters; a capacity knob that shrinks the shape head from
    seq_len x pred_len to out_len x pred_len parameters.
    """
    if out_len is None:
        return z
    return F.adaptive_avg_pool1d(z.permute(0, 2, 1), out_len).permute(0, 2, 1)


class DiSTeL(nn.Module):
    """DiSTeL: trend, dispersion-scaled shape and input-space residual heads.

    `Linear_S` is BIAS-FREE and zero-initialised, so the model starts with the
    shape branch contributing exactly 0. `Linear_T` and `Linear_R` keep the
    default nn.Linear initialisation. The heads are created in the order
    Linear_T, Linear_R, Linear_S, so the initial weights for a given seed do not
    depend on anything else.

    Parameters
    ----------
    period_n : int
        Block length n of the STD decomposition. Set to the dominant seasonal
        period where one exists.
    kernel_size : int
        Moving-average window of the trend branch (DLinear's default, 25).
        Independent of `period_n`.
    scale : {"last", "mean", "geomean", "median", "ewma", "none"}, default "geomean".
        The scale functional phi(D):
        "last"     phi(D) = D_K, the dispersion of the last block;
        "mean"     arithmetic mean of the K block dispersions;
        "geomean"  exp(mean(log D)) over blocks -- the DEFAULT;
        "median"   median of the block dispersions;
        "ewma"     exponentially weighted mean over blocks, newest first, with
                   decay `ewma_lambda` ("last" is its lambda -> 1 limit and
                   "mean" its lambda -> 0 limit);
        "none"     CAPACITY CONTROL: the shape head is fed the un-normalised
                   detrended window X - T and its output is not rescaled, i.e.
                   the branch is Linear_S(X - T). R' is unchanged.
        A predicted dispersion is not offered: it would make the model bilinear
        in its parameters.
    ewma_lambda : float
        Decay of the "ewma" scale functional, in (0, 1]. Ignored otherwise.
    level_correction : bool, default True
        The `- a ... + a` on the trend head. With it, a constant window c1 maps
        to c + bias whatever the weights (unit level gain); without it the trend
        head is DLinear's Linear_T(T_MA).
    anchor : {"trend", "last"}, default "trend"
        The value the level correction subtracts and adds back:
        "trend" -> T_last = T_MA[L];
        "last"  -> X_L, the last observation, as in NLinear:
                   y_T = Linear_T(T_MA - X_L) + X_L.
        Ignored without the level correction.
    branch : bool, default True
        ABLATION. False drops the dispersion-scaled branch. The residual head
        then receives what the trend branch alone leaves of the window,
        X - T_MA = R_MA, so the model is DLinear with the level correction on
        its trend head ("Backbone" in models/__init__.py). No Linear_S is
        created.
    std_len : int or None
        If set, S (or X - T under `scale="none"`) is average-pooled to this many
        steps before the shape head. Capacity knob.
    stats : {"block", "sliding"}
        Passed to STDDecompose; "block" is the block-wise decomposition above.
    eps_mode, eps_rel, eps : the dispersion floor, see STDDecompose. "relative"
        (the default) floors D at `eps_rel * (window range)`, so the floor
        follows the amplitude of each channel whatever the data scaling.
    """

    _SCALES = ("last", "mean", "geomean", "median", "ewma", "none")
    _ANCHORS = ("trend", "last")

    def __init__(self, seq_len, pred_len, channels, period_n, kernel_size=25,
                 individual=False, scale="geomean", ewma_lambda=0.5,
                 level_correction=True, anchor="trend", branch=True, std_len=None,
                 stats="block", eps_mode="relative", eps_rel=1e-2, eps=1e-3):
        super().__init__()
        if scale not in self._SCALES:
            raise ValueError(f"scale must be one of {self._SCALES}, got {scale!r}")
        if not 0.0 < ewma_lambda <= 1.0:
            raise ValueError(f"ewma_lambda must lie in (0, 1], got {ewma_lambda}")
        if anchor not in self._ANCHORS:
            raise ValueError(f"anchor must be one of {self._ANCHORS}, got {anchor!r}")

        self.ma = MovingAvgDecompose(kernel_size)
        self.std = STDDecompose(period_n, eps=eps, mode=stats,
                                eps_mode=eps_mode, eps_rel=eps_rel)
        self.individual = individual
        self.scale = scale
        self.ewma_lambda = ewma_lambda
        self.level_correction = level_correction
        self.anchor = anchor
        self.branch = branch
        self.std_len = std_len

        # trend and residual heads
        self.lin_T = make_linear_bank(seq_len, pred_len, channels, individual)
        self.lin_R = make_linear_bank(seq_len, pred_len, channels, individual)

        if not branch:
            return      # Backbone control: no shape head

        # shape head: bias-free and zero-initialised
        self.lin_S = make_linear_bank(std_len or seq_len, pred_len, channels,
                                      individual)
        for lin in (self.lin_S if individual else [self.lin_S]):
            lin.bias = None
        _zero_init(self.lin_S, individual)

    # -- phi(D) -------------------------------------------------------------
    def _blocks(self, series):
        """The K distinct per-block values of a block-constant [B, L, C] series.

        Right-aligned stride-n subsample, so the LAST sampled step is the last
        look-back step.
        """
        n = self.std.n
        return series[:, (series.shape[1] - 1) % n::n, :]

    def _phi(self, D):
        """The reconstruction scale, [B, 1, C], read off the observed window."""
        if self.scale == "last":
            return D[:, -1:, :]
        blocks = self._blocks(D)
        if self.scale == "mean":
            return blocks.mean(dim=1, keepdim=True)
        if self.scale == "geomean":
            return torch.exp(torch.log(blocks).mean(dim=1, keepdim=True))
        if self.scale == "median":
            return blocks.median(dim=1, keepdim=True).values
        # ewma: weights lam * (1 - lam)^k, k = 0 at the LAST block, renormalised
        # over the K available blocks so that phi(d 1) = d exactly.
        K = blocks.shape[1]
        age = torch.arange(K - 1, -1, -1, device=D.device, dtype=D.dtype)
        w = (1.0 - self.ewma_lambda) ** age
        w = (w / w.sum()).view(1, K, 1)
        return (blocks * w).sum(dim=1, keepdim=True)

    def forward_parts(self, x):
        """Returns (y_hat, trend_part, dispersion_part, residual_part, phi_D)."""
        T_MA, R_MA = self.ma(x)

        # branch 1: level-corrected trend, about T_MA[L] or X_L
        if self.level_correction:
            a = x[:, -1:, :] if self.anchor == "last" else T_MA[:, -1:, :]
            trend = (apply_linear_bank(self.lin_T, T_MA - a, self.individual)
                     + a)
        else:
            trend = apply_linear_bank(self.lin_T, T_MA, self.individual)

        if not self.branch:
            # Backbone control: the residual head takes all of X - T_MA
            resid = apply_linear_bank(self.lin_R, R_MA, self.individual)
            return trend + resid, trend, torch.zeros_like(trend), resid, None

        T, D, S = self.std(x)

        # branch 2: predicted shape x observed scale
        if self.scale == "none":
            # capacity control: no normalisation, no rescaling
            phi_D = None
            disp = apply_linear_bank(self.lin_S, _pool_time(x - T, self.std_len),
                                     self.individual)
        else:
            phi_D = self._phi(D)                                # [B, 1, C]
            disp = apply_linear_bank(self.lin_S, _pool_time(S, self.std_len),
                                     self.individual) * phi_D

        # branch 3: what branches 1 and 2 leave of the window (= T - T_MA)
        R_prime = x - T_MA - S * D
        resid = apply_linear_bank(self.lin_R, R_prime, self.individual)

        return trend + disp + resid, trend, disp, resid, phi_D

    def forward(self, x):
        return self.forward_parts(x)[0]
