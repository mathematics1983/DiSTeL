"""
Train and evaluate DiSTeL and its ablation variants on ILI.

For every horizon in the config, every seed and every model it:
  1. seeds every RNG and builds the model (models/__init__.py::build_model);
  2. trains it with Adam on the MSE loss, early-stopping on the validation loss
     and restoring the best-validation weights (utils/train.py);
  3. evaluates it on the test split (utils/evaluation.py).

Outputs, under --out (default results/):
  runs.jsonl     one line per (model, pred_len, seed): config, epochs run,
                 test MSE / MAE / R2 / SMAPE, training time. The run is
                 RESUMABLE: a line already present is not recomputed.
  summary.csv    mean and std over the seeds, per model and horizon
  summary.md     the same, as a Markdown table (MSE and R2)
  plots/         example test forecasts (only with --plot N)

Usage:
  python run.py                                      # everything: 9 models x 4 horizons x 5 seeds
  python run.py --models DiSTeL                      # the proposed model only
  python run.py --pred_lens 24 --seeds 42            # one horizon, one seed
  python run.py --seeds 42 --check reference/ILI_seed42.json
                                                     # compare with the stored results

MSE, MAE and R2 are computed on the z-scored series (the space the LTSF
literature reports); SMAPE in the original units. See utils/evaluation.py.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import yaml

from data.data_loader import load_ili
from models import AVAILABLE_MODELS, build_model
from utils.evaluation import evaluate, plot_predictions
from utils.formatting import format_number
from utils.lr_schedules import make_schedule
from utils.train import train

ARCH_KEYS = ("period", "kernel_size", "scale", "ewma_lambda")
METRICS = ("MSE", "MAE", "R2", "SMAPE")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/ILI.yaml")
    p.add_argument("--models", nargs="+", default=None, choices=AVAILABLE_MODELS,
                   help="subset of the models in the config (default: all of them)")
    p.add_argument("--pred_lens", nargs="+", type=int, default=None,
                   help="horizons (default: the config's pred_lens)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="seeds (default: the config's seeds)")
    p.add_argument("--out", default="results", help="output folder")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--plot", type=int, default=0, metavar="N",
                   help="save N example test forecasts per run (channel OT) under <out>/plots")
    p.add_argument("--check", default=None, metavar="JSON",
                   help="compare the seed-42 results with a reference file "
                        "(reference/ILI_seed42.json) and report the relative differences")
    p.add_argument("--quiet", action="store_true", help="no per-epoch logs")
    return p.parse_args()


def model_config(cfg, name):
    """The config of `name`: the file's `defaults`, overridden by its own block."""
    out = dict(cfg.get("defaults") or {})
    out.update((cfg["models"].get(name) or {}))
    return out


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["model"], r["pred_len"], r["seed"])] = r
    return done


def run_one(name, H, seed, mcfg, data, device, args):
    trainX, trainY, validX, validY, testX, testY, scaler = data
    seq_len, channels = trainX.shape[1], trainX.shape[-1]

    model = build_model(name, seq_len, H, channels, seed,
                        **{k: mcfg.get(k) for k in ARCH_KEYS})
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=mcfg["lr"])
    steps_per_epoch = max(1, -(-len(trainX) // mcfg["batch_size"]))   # ceil
    schedule = make_schedule(mcfg["lradj"], optimizer, mcfg["lr"], mcfg["epochs"],
                             steps_per_epoch, warmup_epochs=mcfg.get("warmup_epochs", 0),
                             lr_min=mcfg.get("lr_min", 0.0))

    model, history = train(
        model, optimizer, torch.nn.MSELoss(), trainX, trainY, validX, validY,
        epochs=mcfg["epochs"], batch_size=mcfg["batch_size"], device=device,
        model_name=f"{name}|H={H}|seed={seed}", verbose=not args.quiet,
        monitor="loss", early_stopping_patience=mcfg["early_stopping_patience"],
        lr_scheduler=schedule, scaler=scaler,
    )
    metrics = evaluate(model, testX, testY, device=device,
                       batch_size=mcfg["batch_size"], scaler=scaler)

    if args.plot > 0:
        plot_predictions(model, testX, testY, model_name=f"{name}_H{H}_s{seed}",
                         problem_name="ILI", n_examples=args.plot,
                         out_dir=os.path.join(args.out, "plots"), device=device,
                         channel=channels - 1, scaler=scaler)

    return {
        "model": name, "pred_len": H, "seed": seed,
        "config": {**mcfg, "seq_len": seq_len, "pred_len": H},
        "n_params": n_params,
        "epochs_run": len(history["train_loss"]),
        "best_val_loss": min(history["val_loss"]),
        **{k: metrics[k] for k in METRICS},
        "train_time_s": history["train_time_seconds"],
        "device": str(device), "torch": torch.__version__,
    }


def summarize(runs, models, pred_lens, out_dir):
    """Mean and std over seeds -> summary.csv, summary.md, and a printed table."""
    rows = []
    for H in pred_lens:
        for m in models:
            rs = [r for r in runs if r["model"] == m and r["pred_len"] == H]
            if not rs:
                continue
            row = {"pred_len": H, "model": m, "n_seeds": len(rs)}
            for k in METRICS:
                v = np.array([r[k] for r in rs], dtype=float)
                row[f"{k}_mean"] = float(v.mean())
                row[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            rows.append(row)
    if not rows:
        return

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def cell(r, k):
        s = format_number(r[f"{k}_mean"])
        return s + (f" ± {format_number(r[f'{k}_std'])}" if r["n_seeds"] > 1 else "")

    lines = ["| H | Model | seeds | MSE | MAE | R² |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['pred_len']} | {r['model']} | {r['n_seeds']} | "
                     f"{cell(r, 'MSE')} | {cell(r, 'MAE')} | {cell(r, 'R2')} |")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("ILI -- test metrics, mean ± std over seeds "
                "(MSE / MAE / R² on the z-scored series)\n\n")
        f.write("\n".join(lines) + "\n")

    print(f"\n{'=' * 84}\nILI -- test metrics (mean ± std over seeds)\n{'=' * 84}")
    print(f"{'H':>3}  {'Model':<15} {'seeds':>5}  {'MSE':>22} {'MAE':>22} {'R2':>22}")
    for r in rows:
        print(f"{r['pred_len']:>3}  {r['model']:<15} {r['n_seeds']:>5}  "
              f"{cell(r, 'MSE'):>22} {cell(r, 'MAE'):>22} {cell(r, 'R2'):>22}")
    print("=" * 84)


def check_reference(runs, path):
    """Relative differences of the seed-42 runs from the stored reference values."""
    with open(path) as f:
        ref = json.load(f)["results"]
    print(f"\nComparison with {path} (seed 42):")
    print(f"{'H':>3}  {'Model':<15} {'MSE':>10} {'ref MSE':>10} {'rel.diff':>10}")
    worst = 0.0
    for r in sorted(runs, key=lambda r: (r["pred_len"], r["model"])):
        if r["seed"] != 42:
            continue
        ref_r = ref.get(str(r["pred_len"]), {}).get(r["model"])
        if ref_r is None:
            continue
        d = abs(r["MSE"] - ref_r["MSE"]) / ref_r["MSE"]
        worst = max(worst, d)
        print(f"{r['pred_len']:>3}  {r['model']:<15} {r['MSE']:>10.6f} {ref_r['MSE']:>10.6f} {d:>10.2e}")
    print(f"largest relative MSE difference: {worst:.2e}")


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    models = args.models or list(cfg["models"])
    unknown = [m for m in models if m not in AVAILABLE_MODELS]
    if unknown:
        sys.exit(f"config lists unknown model(s) {unknown}; available: {AVAILABLE_MODELS}")
    pred_lens = args.pred_lens or cfg["pred_lens"]
    seeds = args.seeds or cfg["seeds"]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] device={device}  torch={torch.__version__}")
    print(f"[INFO] models={models}\n[INFO] pred_lens={pred_lens}  seeds={seeds}")

    os.makedirs(args.out, exist_ok=True)
    runs_path = os.path.join(args.out, "runs.jsonl")
    done = load_done(runs_path)

    seq_lens = {model_config(cfg, m)["seq_len"] for m in models}
    for H in pred_lens:
        data = {L: load_ili(seq_len=L, pred_len=H) for L in seq_lens}
        for seed in seeds:
            for name in models:
                if (name, H, seed) in done:
                    print(f"[skip] {name} H={H} seed={seed} (already in {runs_path})")
                    continue
                mcfg = model_config(cfg, name)
                rec = run_one(name, H, seed, mcfg, data[mcfg["seq_len"]], device, args)
                done[(name, H, seed)] = rec
                with open(runs_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{name}|H={H}|seed={seed}] TEST  "
                      + "  ".join(f"{k}={format_number(rec[k])}" for k in METRICS)
                      + f"  epochs={rec['epochs_run']}  time={rec['train_time_s']:.1f}s")

    runs = [r for (m, H, s), r in done.items()
            if m in models and H in pred_lens and s in seeds]
    summarize(runs, models, pred_lens, args.out)
    if args.check:
        check_reference(runs, args.check)


if __name__ == "__main__":
    main()
