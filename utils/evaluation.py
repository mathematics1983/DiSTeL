"""
Evaluation metrics, a single evaluate() entry point, and a prediction-plotting
helper, shared by utils/train.py (per-epoch validation logging) and run.py
(test-set performance and optional example forecast plots).
"""

import os

import numpy as np
import torch


def _to_numpy(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


@torch.no_grad()
def predict_in_batches(model, X, device=None, batch_size: int = 64) -> torch.Tensor:
    """
    Runs `model` over `X` in chunks of `batch_size` and returns the concatenated
    predictions on CPU.

    Feeding a whole validation/test tensor through an encoder-decoder Transformer
    in a single forward call materialises O(N * L^2) attention activations and
    blows up GPU memory (the DLinear-family models are cheap enough that it never
    mattered, so the per-epoch validation pass and evaluate() used to do exactly
    that). Chunking the inference keeps the peak identical to a training step.

    Handles both the single-tensor and the (y, attns) tuple return
    conventions -- only the first element (the point forecast) is kept.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    was_training = model.training
    model.eval()
    preds = []
    for start in range(0, X.shape[0], batch_size):
        xb = X[start:start + batch_size].to(device)
        out = model(xb)
        out = out[0] if isinstance(out, tuple) else out
        preds.append(out.detach().cpu())
    if was_training:
        model.train()
    return torch.cat(preds, dim=0)


METRIC_KEYS = ("MSE", "MAE", "SMAPE", "R2")


def compute_metrics(y_true, y_pred, scaler=None, eps: float = 1e-8) -> dict:
    """
    MSE, MAE and R2 on the SCALED series; SMAPE in the ORIGINAL units.

    Each metric is measured in the space where it means something:

    * MSE / MAE / R2 on the scaled series, because that is the space the LTSF
      literature publishes in. thuml/Autoformer's data_provider and the DLinear
      and PatchTST repos built on it standardize each channel on the training
      split and call their metric() on the standardized tensors --
      `inverse_transform` exists there but is never used in test(). With the
      default z-score scaling (data/data_loader.py::Scaler) MSE is therefore
      directly comparable to their tables: DLinear on ETTh1 is about 0.375 at
      T=96 and 0.405 at T=192.

    * SMAPE in the original units, because it is a RATIO against
      |y_true| + |y_pred|. Standardized data is centred on zero, so the
      denominator passes through 0 and the score is dominated by whichever
      points happen to sit near the mean -- a z-scored SMAPE reads around 75%
      for a model whose real relative error is 38%. In the original units it is
      the relative error it claims to be. (It still blows up on a series that
      is legitimately 0, such as Solar at night.)

    `scaler` is the Scaler that data/data_loader.py applied (the seventh return
    value of load_ili); SMAPE needs it to undo the scaling. Without it SMAPE
    falls back to the scaled series and is not meaningful.

    R2 is averaged over channels, each against ITS OWN mean:

        R2 = mean_c [ 1 - SS_res_c / SS_tot_c ]

    which is sklearn's `r2_score(..., multioutput="uniform_average")`. A single
    pooled mean across all channels (what this used to do) measures the spread
    BETWEEN channels as if it were variance a model could explain, which
    inflates R2 -- on ETTh1 / T=96 the pooled denominator is 2.48x the
    per-channel one and turns a true 0.495 into 0.796. Channels whose target is
    constant over the test set have no variance to explain and are left out of
    the average; if that is every channel, R2 is nan. R2 is invariant under a
    per-channel affine map, so it reads the same in either space and the choice
    of scaling does not affect it.

    Streamed over the first axis: for the wide LSTNet test sets an
    [N, pred_len, C] float32 tensor is several GB, and `y_pred - y_true`,
    `err ** 2`, `abs(err)` all at once would be tens of GB. The inverse scaling
    SMAPE needs happens per chunk for the same reason.
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} disagree.")

    n = y_true.shape[0]
    row_elems = int(np.prod(y_true.shape[1:])) or 1
    total = n * row_elems
    if total == 0:
        return {k: float("nan") for k in METRIC_KEYS}

    n_channels = y_true.shape[-1] if y_true.ndim >= 2 else 1
    other_axes = tuple(range(y_true.ndim - 1))
    rows_per_chunk = max(1, 8_000_000 // row_elems)      # ~8M elements per chunk
    invert = scaler is not None and not scaler.is_identity

    def chunks():
        for s in range(0, n, rows_per_chunk):
            yield (np.asarray(y_true[s:s + rows_per_chunk], dtype=np.float64),
                   np.asarray(y_pred[s:s + rows_per_chunk], dtype=np.float64))

    # Pass 1: the per-channel target means R2's denominator needs. Accumulating
    # sum(y) and sum(y**2) instead would need one pass, but on series with large
    # offsets SS = sum(y**2) - n*mean**2 loses its significant digits to
    # cancellation.
    chan_sum = np.zeros(n_channels, dtype=np.float64)
    for t, _ in chunks():
        chan_sum += t.sum(axis=other_axes)
    chan_mean = chan_sum / (total / n_channels)

    # Pass 2: the error sums on the scaled series, and SMAPE on the same chunk
    # mapped back to the original units.
    sum_sq = sum_abs = sum_smape = 0.0
    ss_res = np.zeros(n_channels, dtype=np.float64)
    ss_tot = np.zeros(n_channels, dtype=np.float64)
    for t, p in chunks():
        err = p - t
        sq = err * err
        sum_sq += float(sq.sum())
        sum_abs += float(np.abs(err).sum())
        ss_res += sq.sum(axis=other_axes)
        ss_tot += ((t - chan_mean) ** 2).sum(axis=other_axes)
        if invert:
            t, p = scaler.inverse_transform(t), scaler.inverse_transform(p)
        sum_smape += float(np.sum(2.0 * np.abs(p - t)
                                  / (np.abs(t) + np.abs(p) + eps)))

    varying = ss_tot > 0.0
    r2 = float(np.mean(1.0 - ss_res[varying] / ss_tot[varying])) if varying.any()         else float("nan")

    return {"MSE": sum_sq / total, "MAE": sum_abs / total,
            "SMAPE": sum_smape / total * 100.0, "R2": r2}


def evaluate(model, testX, testY, device=None, batch_size: int = 64, scaler=None) -> dict:
    """
    Runs `model` on testX and returns MSE/MAE/SMAPE/R2 against testY.

    `scaler` (load_ili's seventh return value) is what puts SMAPE into the
    original units of the series; see compute_metrics.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    y_pred = predict_in_batches(model, testX, device, batch_size)
    return compute_metrics(testY, y_pred, scaler=scaler)


def plot_predictions(model, testX, testY, model_name, problem_name,
                      n_examples: int = 5, out_dir: str = "images",
                      channel: int = 0, device=None, scaler=None) -> list:
    """
    Runs `model` on the first `n_examples` test samples and saves one
    context/ground-truth/prediction plot per example to
    `<out_dir>/{model_name}_{problem_name}_{i}.png` (i = 1..n_examples).

    Only `channel` (default 0) is plotted -- for multivariate datasets with
    many series (e.g. Traffic's 862 sensors) plotting every channel per example
    would be both unreadable and slow to render.

    `scaler` (load_ili's seventh return value) puts the y axis back into the
    original units of the series, matching the reported metrics; without it the
    plot is on the scaled series.

    Returns the list of saved file paths.
    """
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend: safe for headless / CLI use
    import matplotlib.pyplot as plt

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    os.makedirs(out_dir, exist_ok=True)

    n_examples = min(n_examples, testX.shape[0])
    xb = testX[:n_examples].to(device)
    yb = testY[:n_examples]

    with torch.no_grad():
        out = model(xb)
        y_pred = out[0] if isinstance(out, tuple) else out
    y_pred = y_pred.detach().cpu()
    xb = xb.detach().cpu()

    seq_len, pred_len = testX.shape[1], testY.shape[1]
    ctx_axis = np.arange(-seq_len, 0)
    fut_axis = np.arange(0, pred_len)

    paths = []
    for i in range(n_examples):
        if scaler is None:
            ctx = xb[i, :, channel].numpy()
            true = yb[i, :, channel].numpy()
            pred = y_pred[i, :, channel].numpy()
        else:
            # inverse_transform needs the channel axis, so invert then select
            ctx = scaler.inverse_transform(xb[i].numpy())[:, channel]
            true = scaler.inverse_transform(yb[i].numpy())[:, channel]
            pred = scaler.inverse_transform(y_pred[i].numpy())[:, channel]

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(ctx_axis, ctx, color="black", lw=2, label="Context", marker="o", markersize=4)
        ax.plot(fut_axis, true, color="tab:blue", lw=2, label="Real", marker="o", markersize=4)
        ax.plot(fut_axis, pred, color="tab:red", lw=2, ls="--", label="Prediction", marker="o", markersize=4)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{model_name} on {problem_name} -- example {i + 1}", fontsize=14)
        ax.set_xlabel("Time-step", fontsize=14)
        ax.set_ylabel("Value", fontsize=14)
        ax.legend(loc="best", fontsize=12, frameon=False)
        fig.tight_layout()

        path = os.path.join(out_dir, f"{model_name}_{problem_name}_{i + 1}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)

    return paths
