"""
DiSTeL and the eight variants of the ablation study, behind one builder.

Every model exposes forward(x) -> y_hat with x: [B, seq_len, C] and
y_hat: [B, pred_len, C]. The names are those of the paper (Section 4.2):

    DiSTeL          the proposed model, phi = geometric mean of the block
                    dispersions, level correction about T_MA[L]

    -- group 1: the scale functional phi (everything else as in DiSTeL)
    DiSTeL_mean     phi = arithmetic mean of the K block dispersions
    DiSTeL_ewma2    phi = exponentially weighted mean, lambda = 0.2
    DiSTeL_ewma5    phi = exponentially weighted mean, lambda = 0.5
    DiSTeL_last     phi = D_K, the dispersion of the last block

    -- group 2: the architecture
    DiSTeL_nolevel  no level correction: trend head is DLinear's Linear_T(T_MA)
    Backbone        no dispersion-scaled branch: DLinear + level correction
    DLinear         neither (Zeng et al., AAAI 2023)
    DiSTeL_cap      capacity-matched control: the branch is Linear_S(X - T),
                    neither normalised by D nor rescaled by phi(D)

Hyperparameters (training and architecture) live in configs/ILI.yaml; the
builders read only the architecture keys `period`, `kernel_size`, `scale` and
`ewma_lambda`, and each variant pins the one component it changes.

Reproducibility: `build_model` seeds every RNG with `seed` right before the
model is constructed. The seed therefore fixes the initial weights and -- since
training draws from the same global RNG afterwards -- the mini-batch order.
"""

import os
import random

# Must be set before the first cuBLAS call for deterministic GPU matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .DiSTeL import DiSTeL
from .DLinear import DLinear


def _DiSTeL(**fixed):
    """A DiSTeL row: `fixed` pins the component that row changes; everything else
    keeps models/DiSTeL.py's defaults (phi = geometric mean, level correction on,
    anchor = T_MA[L]). `period` is the block length n of the STD decomposition."""
    def build(seq_len, pred_len, channels, period, kernel_size=25, **kw):
        opts = {k: kw[k] for k in ("scale", "ewma_lambda") if kw.get(k) is not None}
        opts.update(fixed)
        return DiSTeL(seq_len, pred_len, channels, period_n=period,
                      kernel_size=kernel_size, **opts)
    return build


def _dlinear(seq_len, pred_len, channels, kernel_size=25, **kw):
    return DLinear(seq_len, pred_len, channels, kernel_size=kernel_size)


MODEL_BUILDERS = {
    # the proposed model
    "DiSTeL": _DiSTeL(),
    # group 1 -- scale functional
    "DiSTeL_mean": _DiSTeL(scale="mean"),
    "DiSTeL_ewma2": _DiSTeL(scale="ewma", ewma_lambda=0.2),
    "DiSTeL_ewma5": _DiSTeL(scale="ewma", ewma_lambda=0.5),
    "DiSTeL_last": _DiSTeL(scale="last"),
    # group 2 -- architecture
    "DiSTeL_nolevel": _DiSTeL(level_correction=False),
    "Backbone": _DiSTeL(branch=False),
    "DLinear": _dlinear,
    "DiSTeL_cap": _DiSTeL(scale="none"),
}

AVAILABLE_MODELS = list(MODEL_BUILDERS)


def set_seed(seed):
    """Seed python / numpy / torch (CPU and every GPU) and force deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(name, seq_len, pred_len, channels, seed, **arch):
    """Seed every RNG with `seed`, then build `name`. Architecture keys whose value
    is None are dropped so the model's own default applies."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Available: {AVAILABLE_MODELS}")
    arch = {k: v for k, v in arch.items() if v is not None}
    set_seed(seed)
    return MODEL_BUILDERS[name](seq_len, pred_len, channels, **arch)
