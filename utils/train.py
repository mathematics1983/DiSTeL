"""
Training loop: mini-batch Adam, per-epoch validation, early stopping and
restoration of the best-validation weights.
"""

import time

import torch

from .evaluation import compute_metrics, predict_in_batches
from .formatting import format_number

_LOWER_IS_BETTER_METRICS = {"loss", "mse", "mae", "smape"}
_HIGHER_IS_BETTER_METRICS = {"r2"}
_VALID_MONITORS = _LOWER_IS_BETTER_METRICS | _HIGHER_IS_BETTER_METRICS


def train(model, optimizer, loss_fn, trainX, trainY, validX, validY,
          epochs: int = 100, batch_size: int = 32, device=None,
          model_name: str = None, verbose: bool = True, log_every: int = 1,
          monitor: str = "loss", min_delta: float = 0.0,
          early_stopping_patience: int = 10, lr_scheduler=None, eval_batch_size: int = None,
          scaler=None):
    """
    Trains `model` with mini-batch gradient descent and logs validation
    performance every `log_every` epochs, e.g.:
        [DLinear] epoch:1/100  loss=0.812345  val_loss=0.798231  MSE=4.7658e+08
                  MAE=7566.106467  SMAPE=19.29%  R2=0.6274  lr=1.00e-03  time=0.42s

    (val_loss is on the scaled series -- it is the training objective -- while
    the metrics are in the original units of the data; see `scaler` below.)

    Parameters
    ----------
    monitor : str
        Which validation quantity decides the "best" checkpoint (the one
        restored into `model` before returning) and drives early stopping.
        One of "loss" (default -- the same objective being optimized, evaluated
        on the validation set), "MSE", "MAE", "SMAPE" (lower is better),
        or "R2" (higher is better). Case-insensitive.
    early_stopping_patience : int or None
        Stop training once `monitor` hasn't improved by more than `min_delta`
        for this many consecutive epochs. Set to None (or 0) to disable and
        always run the full `epochs`.
    lr_scheduler : utils.lr_schedules schedule, torch scheduler, or None
        A schedule from utils/lr_schedules.py (what run.py passes) reproduces
        the reference implementations' `adjust_learning_rate`: its
        `step_epoch(epoch)` runs after the validation pass, and its
        `step_batch()` after every optimizer step, which is what PatchTST's
        one-cycle 'TST' setting needs. A plain torch scheduler is still
        accepted: `ReduceLROnPlateau` is stepped with the monitored validation
        score, any other with no arguments, both once per epoch.
    scaler : data.data_loader.Scaler, optional
        load_ili's seventh return value. The logged validation MSE / MAE /
        SMAPE / R2 are then in the ORIGINAL units of the series, matching what
        evaluate() reports on the test set -- which also means `monitor` selects
        the checkpoint on the same quantity that is finally reported. `val_loss`
        is left on the scaled series, since that is the objective being
        optimized.

    Returns
    -------
    model : the trained model, with the BEST-`monitor` validation weights loaded
            (not necessarily the weights from the final epoch)
    history : dict of per-epoch train loss and validation loss/metrics, plus
              `train_time_seconds` (total wall-clock time spent in this call)
    """
    start_time = time.perf_counter()
    monitor_key = monitor.strip().lower()
    if monitor_key not in _VALID_MONITORS:
        raise ValueError(f"Unknown monitor '{monitor}'. Available: {sorted(_VALID_MONITORS)}")
    higher_is_better = monitor_key in _HIGHER_IS_BETTER_METRICS
    if not early_stopping_patience:
        early_stopping_patience = None

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    eval_batch_size = eval_batch_size or batch_size
    # Validation runs batched through predict_in_batches, so validX stays on CPU.

    name = model_name or model.__class__.__name__
    n = trainX.shape[0]

    def iter_train_batches():
        # trainX/trainY stay on CPU; one shuffled mini-batch at a time is moved.
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            yield trainX[idx].to(device), trainY[idx].to(device)

    history = {"train_loss": [], "val_loss": [], "val_MSE": [], "val_MAE": [], "val_SMAPE": [], "val_R2": [], "epoch_time": []}
    best_score = -float("inf") if higher_is_better else float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    def is_improvement(score):
        return score > best_score + min_delta if higher_is_better else score < best_score - min_delta

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0

        for xb, yb in iter_train_batches():
            optimizer.zero_grad()
            y_hat = model(xb)
            loss = loss_fn(y_hat, yb)
            loss.backward()
            optimizer.step()
            # PatchTST's 'TST' one-cycle advances per batch, not per epoch; the
            # other schedules make this a no-op.
            if lr_scheduler is not None and hasattr(lr_scheduler, "step_batch"):
                lr_scheduler.step_batch()

            running_loss += loss.item() * xb.shape[0]

        epoch_loss = running_loss / n

        model.eval()
        with torch.no_grad():
            # batched to keep peak GPU memory at one mini-batch (a single
            # forward over the whole validation set OOMs the Transformers)
            y_val_hat = predict_in_batches(model, validX, device, eval_batch_size)
            val_loss = loss_fn(y_val_hat, validY).item()
            val_metrics = compute_metrics(validY, y_val_hat, scaler=scaler)

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        for k in ("MSE", "MAE", "SMAPE", "R2"):
            history[f"val_{k}"].append(val_metrics[k])

        score = val_loss if monitor_key == "loss" else val_metrics[monitor_key.upper()]

        if is_improvement(score):
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if lr_scheduler is not None:
            if hasattr(lr_scheduler, "step_epoch"):
                # The reference schedules set the rate for the NEXT epoch, which
                # is why they are called with epoch + 1 (as upstream does).
                lr_scheduler.step_epoch(epoch + 1)
            elif isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler.step(score)
            else:
                lr_scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        history["epoch_time"].append(epoch_time)

        if verbose and (epoch % log_every == 0 or epoch == epochs):
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[{name}] | Epoch:{epoch:3.0f}/{epochs} | Loss={epoch_loss:.6f}  Val_loss={val_loss:.6f}  "
                f"MSE={format_number(val_metrics['MSE'], decimals=6)}  "
                f"MAE={format_number(val_metrics['MAE'], decimals=6)}  "
                f"SMAPE={val_metrics['SMAPE']:.2f}%  R2={val_metrics['R2']:.4f}  "
                f"lr={lr:.2e}  time={epoch_time:.2f}s"
            )

        if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
            if verbose:
                print(f"[{name}] Early stopping at epoch {epoch} "
                      f"(no improvement in val_{monitor_key} for {early_stopping_patience} epochs; "
                      f"best was {best_score:.6f} at epoch {best_epoch})")
            break
    print(70*'-')
    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"[{name}] | Restored best checkpoint from epoch {best_epoch} (Val_{monitor_key}={best_score:.6f})")

    train_time = time.perf_counter() - start_time
    history["train_time_seconds"] = train_time
    if verbose:
        print(f"[{name}] | Training time: {train_time:.2f}s")

    return model, history
