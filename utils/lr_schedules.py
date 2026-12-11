"""
The learning-rate schedules of the reference implementations, so each baseline
trains on the recipe its paper used.

`utils/tools.py::adjust_learning_rate` in thuml/Autoformer -- and in the DLinear
and PatchTST repos built on it -- is a lookup, not a torch scheduler: it rewrites
`param_group["lr"]` once per epoch from a formula picked by the `lradj` flag.
The names below are those flags, reproduced exactly:

    type1     lr * 0.5**(epoch-1)            halve every epoch
              The default of the DLinear / Autoformer / Informer / FEDformer
              runners, so it is what every baseline of that lineage was tuned
              with (their scripts do not pass --lradj).

    type2     a fixed table: epoch 2 -> 5e-5, 4 -> 1e-5, 6 -> 5e-6, 8 -> 1e-6,
              10 -> 5e-7, 15 -> 1e-7, 20 -> 5e-8; other epochs unchanged.
              Note it ignores the configured lr entirely.

    type3     lr while epoch < 3, then lr * 0.9**(epoch-3)
              PatchTST's default, used by its ETTh1 / ETTh2 scripts.

    constant  lr, never adjusted. Used by PatchTST's ILI script.

    TST       one-cycle, stepped per BATCH rather than per epoch:
              torch.optim.lr_scheduler.OneCycleLR(max_lr=lr, epochs=epochs,
              steps_per_epoch=len(train_loader), pct_start=pct_start).
              Used by PatchTST's ETTm1 / ETTm2 / Electricity / Traffic scripts
              (pct_start 0.4 for ETTm*, 0.2 for the two large ones).

    cosine    this repo's own CosineAnnealingLR(+ linear warmup), kept for the
              models that were tuned with it rather than with a reference
              recipe. `warmup_epochs` and `lr_min` apply to this one only.

`make_schedule` returns an object with `step_batch()` and `step_epoch(epoch)`;
utils/train.py calls both and never needs to know which schedule it holds.
"""

import math

import torch

SCHEDULES = ("type1", "type2", "type3", "constant", "TST", "cosine")

# lradj='type2' in the reference code: epoch -> absolute lr.
_TYPE2_TABLE = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}


class _Schedule:
    """Base: a per-epoch rewrite of every param group's lr, like the reference."""

    steps_per_batch = False

    def __init__(self, optimizer, base_lr):
        self.optimizer = optimizer
        self.base_lr = base_lr

    def lr_at(self, epoch):
        """The lr for 1-indexed `epoch`, or None to leave it untouched."""
        raise NotImplementedError

    def step_epoch(self, epoch):
        lr = self.lr_at(epoch)
        if lr is None:
            return self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def step_batch(self):
        pass

    def current_lr(self):
        return self.optimizer.param_groups[0]["lr"]


class _Type1(_Schedule):
    def lr_at(self, epoch):
        return self.base_lr * 0.5 ** (epoch - 1)


class _Type2(_Schedule):
    def lr_at(self, epoch):
        # Unlisted epochs keep whatever the previous one left behind.
        return _TYPE2_TABLE.get(epoch)


class _Type3(_Schedule):
    def lr_at(self, epoch):
        return self.base_lr if epoch < 3 else self.base_lr * 0.9 ** (epoch - 3)


class _Constant(_Schedule):
    def lr_at(self, epoch):
        return self.base_lr


class _Cosine(_Schedule):
    """
    This repo's own schedule: `warmup_epochs` of linear ramp from 1% of the base
    lr, then cosine annealing to `lr_min` over the remaining epochs.
    """

    def __init__(self, optimizer, base_lr, epochs, warmup_epochs=0, lr_min=0.0):
        super().__init__(optimizer, base_lr)
        self.epochs = max(int(epochs), 1)
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.lr_min = lr_min

    def lr_at(self, epoch):
        if epoch <= self.warmup_epochs:
            # 1% -> 100% across the warmup, reaching the base lr at its end
            frac = epoch / max(self.warmup_epochs, 1)
            return self.base_lr * (0.01 + 0.99 * frac)
        span = max(self.epochs - self.warmup_epochs, 1)
        t = min(epoch - self.warmup_epochs - 1, span) / span
        return self.lr_min + (self.base_lr - self.lr_min) * 0.5 * (1 + math.cos(math.pi * t))


class _OneCycle(_Schedule):
    """
    PatchTST's `lradj='TST'`: a torch OneCycleLR stepped once per BATCH. The
    per-epoch call only reports the rate the scheduler has already reached,
    which is what the reference does (`scheduler.get_last_lr()[0]`).
    """

    steps_per_batch = True

    def __init__(self, optimizer, base_lr, epochs, steps_per_epoch, pct_start):
        super().__init__(optimizer, base_lr)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=base_lr, epochs=max(int(epochs), 1),
            steps_per_epoch=max(int(steps_per_epoch), 1), pct_start=pct_start,
        )

    def step_batch(self):
        self.scheduler.step()

    def step_epoch(self, epoch):
        return self.current_lr()


def make_schedule(name, optimizer, base_lr, epochs, steps_per_epoch,
                  pct_start=0.3, warmup_epochs=0, lr_min=0.0):
    """
    Build the schedule `name` (one of SCHEDULES) for `optimizer`.

    `steps_per_epoch` is only used by 'TST', and `warmup_epochs` / `lr_min` only
    by 'cosine'; passing them for the others is harmless.
    """
    if name not in SCHEDULES:
        raise ValueError(f"unknown lradj '{name}'; use one of {SCHEDULES}.")
    if name == "type1":
        return _Type1(optimizer, base_lr)
    if name == "type2":
        return _Type2(optimizer, base_lr)
    if name == "type3":
        return _Type3(optimizer, base_lr)
    if name == "constant":
        return _Constant(optimizer, base_lr)
    if name == "TST":
        return _OneCycle(optimizer, base_lr, epochs, steps_per_epoch, pct_start)
    return _Cosine(optimizer, base_lr, epochs, warmup_epochs, lr_min)
