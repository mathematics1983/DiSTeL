"""
Loader of the ILI (national_illness) benchmark, reproducing `Dataset_Custom` of
thuml/Autoformer -- data_provider/data_loader.py, the loader through which the
DLinear, Autoformer and FEDformer papers report ILI:

  * the target column `OT` is moved last;
  * the split is chronological and computed in raw time steps:
    n_train = int(0.7 N), n_test = int(0.2 N), validation the remainder
    (676 / 97 / 193 weeks for N = 966);
  * the validation and test blocks start `seq_len` steps before their first
    target, so the look-back overlaps the previous split but no target is shared;
  * every channel is z-scored with the mean / std of the TRAINING block only;
  * the target of a window is the contiguous block of `pred_len` steps right
    after it (the multi-step LTSF protocol).

    load_ili(seq_len, pred_len)
        -> trainX, trainY, validX, validY, testX, testY, scaler

All tensors are float32, shaped [N, seq_len, C] / [N, pred_len, C].
"""

import os

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ILI_CSV = os.path.join(_THIS_DIR, "ILI", "national_illness.csv")


class Scaler:
    """
    The per-channel affine map `scaled = (raw - center) / scale`, kept so that
    evaluation can undo it (SMAPE is reported in the original units).

    `fit` uses the TRAINING rows only: center = mean, scale = std (sklearn's
    StandardScaler, as in the reference implementations). A channel with no
    spread over the training rows keeps scale 1.0.
    """

    def __init__(self, center, scale):
        self.center = np.asarray(center, dtype=np.float64).reshape(1, 1, -1)
        self.scale = np.asarray(scale, dtype=np.float64).reshape(1, 1, -1)

    @classmethod
    def fit(cls, train_rows):
        train_rows = np.asarray(train_rows, dtype=np.float64)
        center = train_rows.mean(axis=0)
        scale = train_rows.std(axis=0)
        return cls(center, np.where(scale == 0, 1.0, scale))

    def _broadcast(self, ndim):
        shape = (1,) * (ndim - 1) + (-1,)
        return self.center.reshape(shape), self.scale.reshape(shape)

    def transform(self, a):
        """Original units -> scaled, for any [..., C] array; keeps a float dtype."""
        a = np.asarray(a)
        center, scale = self._broadcast(a.ndim)
        out = (a - center) / scale
        dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.float32
        return out.astype(dtype, copy=False)

    def inverse_transform(self, a):
        """Scaled -> original units, for any [..., C] array. Returns float64."""
        a = np.asarray(a, dtype=np.float64)
        center, scale = self._broadcast(a.ndim)
        return a * scale + center

    @property
    def is_identity(self):
        return bool(np.all(self.center == 0.0) and np.all(self.scale == 1.0))


def _read_csv():
    """The raw CSV; an uncompressed national_illness.csv wins over the .gz."""
    for path in (ILI_CSV, ILI_CSV + ".gz"):
        if os.path.exists(path):
            return pd.read_csv(path)
    raise FileNotFoundError(f"ILI data not found at {ILI_CSV}[.gz].")


def load_ili(seq_len=104, pred_len=24, target="OT", train_ratio=0.7, verbose=True):
    """See the module docstring. Returns the six tensors and the fitted Scaler."""
    df_raw = _read_csv()

    # upstream reorders the columns to ['date'] + others + [target]
    others = [c for c in df_raw.columns if c not in ("date", target)]
    df_raw = df_raw[["date"] + others + [target]]

    n = len(df_raw)
    n_train = int(n * train_ratio)
    n_test = int(n * 0.2)
    n_valid = n - n_train - n_test

    border1s = [0, n_train - seq_len, n - n_test - seq_len]
    border2s = [n_train, n_train + n_valid, n]

    data = df_raw[df_raw.columns[1:]].to_numpy(dtype=np.float32)
    scaler = Scaler.fit(data[border1s[0]:border2s[0]])
    data = scaler.transform(data)

    dates = pd.to_datetime(df_raw["date"]).to_numpy()
    out = []
    if verbose:
        print(f"[ILI] chronological {n_train}/{n_valid}/{n_test} split "
              f"(seq_len={seq_len}, pred_len={pred_len}):")
    for split_name, b1, b2 in zip(("train", "valid", "test"), border1s, border2s):
        block = data[b1:b2]
        n_windows = len(block) - seq_len - pred_len + 1
        if n_windows <= 0:
            raise ValueError(f"ILI {split_name} split spans {len(block)} steps, too short "
                             f"for seq_len={seq_len} + pred_len={pred_len}.")
        span = sliding_window_view(block, seq_len + pred_len, axis=0).transpose(0, 2, 1)
        span = span[:n_windows]                           # [n_windows, seq_len + pred_len, C]
        X, Y = span[:, :seq_len, :], span[:, seq_len:, :]
        out += [torch.tensor(np.ascontiguousarray(X), dtype=torch.float32),
                torch.tensor(np.ascontiguousarray(Y), dtype=torch.float32)]
        if verbose:
            first = pd.Timestamp(dates[b1 + seq_len]).date()   # first predicted step
            last = pd.Timestamp(dates[b2 - 1]).date()
            print(f"  {split_name:<6}: {first} -> {last}  ({n_windows} windows)")

    return (*out, scaler)
