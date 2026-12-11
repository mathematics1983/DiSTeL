"""
Decomposition modules and linear-head helpers shared by DiSTeL and DLinear
(models/DiSTeL.py, models/DLinear.py).

Decompositions (both non-trainable pre-processing steps):
    - MovingAvgDecompose : classic DLinear trend/seasonal split (Zeng et al., 2023)
    - STDDecompose       : Seasonal-Trend-Dispersion decomposition (Dudek, TKDE 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvgDecompose(nn.Module):
    """Classic DLinear decomposition: trend = moving average, seasonal = residual."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: [B, L, C]
        pad_front = (self.kernel_size - 1) // 2
        pad_end = self.kernel_size - 1 - pad_front
        front = x[:, 0:1, :].repeat(1, pad_front, 1)
        end = x[:, -1:, :].repeat(1, pad_end, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        trend = self.avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return trend, seasonal


def _replicate_pad(x, n):
    """Replicate-pad [B, L, C] along time so a length-`n` sliding window stays centered.

    Same padding convention as MovingAvgDecompose above (first/last step repeated),
    so the sliding STD statistics below are directly comparable to DLinear's trend.
    """
    pad_front = (n - 1) // 2
    pad_end = n - 1 - pad_front
    front = x[:, :1, :].repeat(1, pad_front, 1)
    end = x[:, -1:, :].repeat(1, pad_end, 1)
    return torch.cat([front, x, end], dim=1)


def _sliding_mean_std(x, n):
    """Centered rolling mean and (Bessel-corrected) std over a length-`n` window.

    Returns two [B, L, C] tensors, one value per time step -- unlike the block
    version, which produces one value per block of `n` steps. Computed with two
    AvgPool1d passes (E[x] and E[x^2]) so it costs the same as DLinear's moving
    average; the variance is clamped at 0 before the sqrt because E[x^2] - E[x]^2
    can go slightly negative in float32 on near-constant windows.

    The `n / (n - 1)` factor makes this the UNBIASED (sample) std, matching
    torch.std's default, so that switching a model between `mode="block"` and
    `mode="sliding"` does not also silently change the scale of D.
    """
    xp = _replicate_pad(x, n).permute(0, 2, 1)                 # [B, C, L + n - 1]
    m = F.avg_pool1d(xp, kernel_size=n, stride=1)              # [B, C, L]
    m2 = F.avg_pool1d(xp * xp, kernel_size=n, stride=1)
    var = (m2 - m * m).clamp(min=0.0)
    if n > 1:
        var = var * (n / (n - 1))
    return m.permute(0, 2, 1), var.sqrt().permute(0, 2, 1)


class STDDecompose(nn.Module):
    """
    Seasonal-Trend-Dispersion decomposition (Dudek, TKDE 2023), block-wise:
        trend      T_i = mean of block i
        dispersion D_i = std of block i          (heteroscedasticity-aware component)
        seasonal   S_i = (block_i - T_i) / D_i   (centered, normalized "shape")

    Reconstruction is MULTIPLICATIVE: y = S * D + T   (eq. 9 in the paper).

    Two options extend the original formulation; BOTH default to the paper's
    behaviour, so existing models are unaffected:

    `mode`
        "block"   (default) -- non-overlapping blocks of `period_n` steps, exactly
                  as in the paper. T and D are piecewise constant: a look-back of
                  L = 336 with n = 24 yields only K = 14 distinct values each.
        "sliding" -- stride-1 rolling statistics instead. Three consequences:
                  (1) the decomposition becomes SHIFT-EQUIVARIANT. With blocks,
                      sliding the look-back window by one step re-cuts every block
                      boundary, so the same absolute timestamp lands at a different
                      within-block position from one training sample to the next and
                      the seasonal head sees inconsistently phased inputs. DLinear's
                      moving average has no such problem.
                  (2) T becomes IDENTICAL to DLinear's moving-average trend (same
                      kernel length, same padding), so the trend branch inherits the
                      baseline's behaviour and the dispersion is the only addition.
                  (3) no padding is needed, so the `pad` branch below never fires.
                  Caveat for the write-up: if "sliding" is what wins, the method is
                  better described as "DLinear + dispersion normalization" than as
                  Dudek's block decomposition -- the claim changes, not just a flag.

    `eps_mode`
        "absolute" (default) -- D is floored at the fixed constant `eps`.
        "relative" -- D is floored at `eps_rel * (window max - window min)`,
                  computed per (sample, channel), itself floored at `eps`. This
                  matters under MIN-MAX data scaling: a channel that is nearly flat
                  inside the look-back has D ~ 0, and S = (x - T) / D then explodes
                  to enormous values that no downstream linear head can undo. A
                  fixed 1e-3 floor is meaningless there because it is not tied to
                  the amplitude the channel actually has; a floor proportional to
                  the window's own range self-scales to whatever the channel's
                  dynamic range happens to be.
    """

    def __init__(self, period_n: int, eps: float = 1e-3,
                 mode: str = "block", eps_mode: str = "absolute", eps_rel: float = 1e-2):
        super().__init__()
        if mode not in ("block", "sliding"):
            raise ValueError(f"mode must be 'block' or 'sliding', got {mode!r}")
        if eps_mode not in ("absolute", "relative"):
            raise ValueError(f"eps_mode must be 'absolute' or 'relative', got {eps_mode!r}")
        self.n = period_n
        self.eps = eps
        self.mode = mode
        self.eps_mode = eps_mode
        self.eps_rel = eps_rel

    def _floor(self, x):
        """Lower bound for D, shaped [B, 1, C] so it broadcasts over time."""
        if self.eps_mode == "absolute":
            return None
        rng = x.amax(dim=1, keepdim=True) - x.amin(dim=1, keepdim=True)
        return (self.eps_rel * rng).clamp(min=self.eps)

    def forward(self, x):
        if self.mode == "sliding":
            T, D = _sliding_mean_std(x, self.n)
            floor = self._floor(x)
            D = D.clamp(min=self.eps) if floor is None else torch.maximum(D, floor)
            return T, D, (x - T) / D

        B, L, C = x.shape
        n = self.n
        # Pad UP to the next multiple of n. The old form, `pad = L - (L // n) * n`,
        # left-pads by the remainder r = L mod n, which lands on a multiple of n
        # only when 2r is one: it happens to work for n | L (r = 0) and for
        # r = n/2 (which is why n=96 at L=336 was fine), and raises a shape error
        # for every other block length -- n=144 at L=336, say.
        pad = (n - L % n) % n
        K = (L + pad) // n
        if pad > 0:
            # left-pad by repeating the first step so the length divides evenly.
            # Padding on the LEFT (not the right) keeps the blocks right-aligned,
            # i.e. the last block always ends exactly at the final look-back step --
            # which is the reference point every decoder below uses.
            x = torch.cat([x[:, :1, :].repeat(1, pad, 1), x], dim=1)
            L = x.shape[1]
            K = L // n

        floor = self._floor(x)
        x_blocks = x.view(B, K, n, C)
        T_block = x_blocks.mean(dim=2, keepdim=True)
        D_block = x_blocks.std(dim=2, keepdim=True)
        D_block = (D_block.clamp(min=self.eps) if floor is None
                   else torch.maximum(D_block, floor.unsqueeze(1)))
        S_block = (x_blocks - T_block) / D_block

        T = T_block.expand(-1, -1, n, -1).reshape(B, K * n, C)
        D = D_block.expand(-1, -1, n, -1).reshape(B, K * n, C)
        S = S_block.reshape(B, K * n, C)

        if pad > 0:
            T, D, S = T[:, pad:, :], D[:, pad:, :], S[:, pad:, :]
        return T, D, S


def make_linear_bank(seq_len, pred_len, channels, individual):
    if individual:
        return nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(channels)])
    return nn.Linear(seq_len, pred_len)


def apply_linear_bank(bank, x, individual):
    # x: [B, L, C] -> [B, pred_len, C]
    x = x.permute(0, 2, 1)  # [B, C, L]
    if individual:
        out = torch.stack([bank[c](x[:, c, :]) for c in range(x.shape[1])], dim=1)
    else:
        out = bank(x)
    return out.permute(0, 2, 1)
