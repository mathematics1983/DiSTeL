# DiSTeL: Dispersion-Scaled Temporal Linear Forecasting

Reference implementation of **DiSTeL**, the model proposed in

> I. E. Livieris, *DiSTeL: dispersion-scaled temporal linear forecasting for
> long-term time series*, submitted to Expert Systems with Applications.

The repository trains and evaluates DiSTeL and all eight variants of the
paper's ablation study on the **ILI** (influenza-like illness) benchmark, at the
four horizons H ∈ {24, 36, 48, 60} and with the five seeds of the paper. Everything
needed is included: the model, the data, the configuration and the
reference results. A full run takes about 20 minutes on a laptop CPU.

## The model

The look-back window X ∈ ℝ^{L×C} is split by two decompositions: a moving
average (T_MA, X − T_MA), and a block-wise seasonal–trend–dispersion (STD)
decomposition into blocks of n steps with block means T, block standard
deviations D and normalised shape S = (X − T) / D. Three linear heads map the
three summands of the exact decomposition X = T_MA + R′ + S ⊙ D to the horizon:

```
ŷ = L_T(T_MA − T_last) + T_last      trend branch with level correction
  + L_S(S) · φ(D)                    dispersion-scaled branch: predicted shape × observed scale
  + L_R(R′),   R′ = X − T_MA − S ⊙ D  input-space residual (= T − T_MA)
```

φ(D) is read off the observed window (by default the geometric mean of the K block
dispersions), so the only product in the model is a predicted shape times an
observed scale. The model is trained end to end with one MSE loss in a single
stage. See [`models/DiSTeL.py`](models/DiSTeL.py).

## Models

| name in code | paper | what changes with respect to DiSTeL |
|---|---|---|
| `DiSTeL` | DiSTeL | — (φ = geometric mean) |
| `DiSTeL_mean` | DiSTeL<sub>mean</sub> | φ = arithmetic mean of the block dispersions |
| `DiSTeL_ewma2` | DiSTeL<sub>ewma2</sub> | φ = exponentially weighted mean, λ = 0.2 |
| `DiSTeL_ewma5` | DiSTeL<sub>ewma5</sub> | φ = exponentially weighted mean, λ = 0.5 |
| `DiSTeL_last` | DiSTeL<sub>last</sub> | φ = D_K, the dispersion of the last block |
| `DiSTeL_nolevel` | DiSTeL<sub>nolevel</sub> | no level correction: trend head L_T(T_MA) |
| `Backbone` | Backbone | no dispersion-scaled branch: L_T(T_MA − T_last) + T_last + L_R(X − T_MA) |
| `DLinear` | DLinear | neither level correction nor branch (Zeng et al., AAAI 2023) |
| `DiSTeL_cap` | DiSTeL<sub>cap</sub> | capacity-matched control: branch L_S(X − T), neither normalised nor rescaled |

The first four variants form ablation group 1 (the scale functional φ) and the
last four form group 2 (the architecture). The variants are built in
[`models/__init__.py`](models/__init__.py).

## Installation

Python ≥ 3.8 and PyTorch ≥ 1.12. A GPU is not needed.

```bash
git clone https://github.com/ioannislivieris/DiSTeL.git
cd DiSTeL
pip install -r requirements.txt
```

## Running

```bash
# everything: 9 models x 4 horizons x 5 seeds (180 runs)
python run.py

# DiSTeL only
python run.py --models DiSTeL

# one horizon and one seed, with 3 example forecasts per run
python run.py --pred_lens 24 --seeds 42 --plot 3

# reproduce the reference results (seed 42) and compare with them
python run.py --seeds 42 --check reference/ILI_seed42.json
```

Run `python run.py --help` for all options. Interrupted runs resume where they
stopped: a (model, horizon, seed) triple already in `results/runs.jsonl` is not
recomputed.

### Outputs (`results/`)

| file | content |
|---|---|
| `runs.jsonl` | one line per (model, horizon, seed): configuration, number of parameters, epochs run, test MSE / MAE / R² / SMAPE, training time |
| `summary.csv` | mean and standard deviation over the seeds, per model and horizon |
| `summary.md` | the same as a Markdown table |
| `plots/` | example test forecasts of the target `OT` (only with `--plot N`) |

## Experimental protocol

* **Data**: ILI, 7 weekly series from 2002 to 2020 (966 steps). Chronological
  70/10/20 split (676 / 97 / 193 weeks). Each channel is z-scored with
  training-split statistics. See [`data/ILI/README.md`](data/ILI/README.md).
* **Task**: multivariate multi-step forecasting. The model sees L = 104 weeks
  and predicts the next H ∈ {24, 36, 48, 60} weeks.
* **Hyperparameters** ([`configs/ILI.yaml`](configs/ILI.yaml)), shared by all nine
  models: block length n = 26, moving-average kernel 25, Adam with lr = 0.01,
  batch size 32, at most 20 epochs, early stopping on the validation MSE with
  patience 10, and the best-validation weights restored. The learning rate
  follows a cosine schedule, except for DLinear, which uses its reference
  schedule (the rate halves every epoch).
* **Seeds**: 42, 1983, 2024, 1995, 2012. A seed fixes the initial weights and the
  mini-batch order. The splits are the same for every seed.
* **Metrics**: MSE, MAE and R² on the z-scored series, which is the space the
  long-term forecasting literature reports in. R² is averaged over the
  channels. SMAPE is computed in the original units. See
  [`utils/evaluation.py`](utils/evaluation.py).

## Reference results

[`reference/ILI_seed42.json`](reference/ILI_seed42.json) holds the seed-42 test
metrics of the paper's experiments. Running
`python run.py --seeds 42 --check reference/ILI_seed42.json` retrains the 36
(model, horizon) pairs and compares the results with these values. On CPU
(PyTorch 1.12) the test MSE matched to a relative difference below 1e-7 in every case.

Test MSE, seed 42 (lower is better; the best value per horizon is in bold):

| Model | H = 24 | H = 36 | H = 48 | H = 60 |
|---|---:|---:|---:|---:|
| DiSTeL | 1.8899 | **1.7416** | **1.6865** | **1.9254** |
| DiSTeL_mean | **1.8896** | 1.7495 | 1.6887 | 1.9366 |
| DiSTeL_ewma2 | 1.9576 | 1.7884 | 1.7045 | 1.9404 |
| DiSTeL_ewma5 | 2.0161 | 1.8934 | 1.7803 | 1.9730 |
| DiSTeL_last | 2.0058 | 2.0385 | 1.9143 | 2.0635 |
| DiSTeL_nolevel | 1.9184 | 2.3300 | 2.1833 | 2.0664 |
| Backbone | 2.0410 | 1.9194 | 1.8502 | 1.9692 |
| DLinear | 2.2812 | 2.4591 | 2.3263 | 2.4487 |
| DiSTeL_cap | 2.0597 | 1.9806 | 1.8849 | 1.9828 |

## Repository layout

```
run.py                  training / evaluation driver
configs/ILI.yaml        hyperparameters of every model
models/DiSTeL.py        the DiSTeL model
models/DLinear.py       DLinear (ablation)
models/decomposition.py moving-average and STD decompositions, linear heads
models/__init__.py      the nine models and the seeded builder
data/data_loader.py     ILI loader: split, scaling, windowing
data/ILI/               the dataset
utils/train.py          training loop with early stopping
utils/evaluation.py     metrics (MSE, MAE, R², SMAPE) and forecast plots
utils/lr_schedules.py   learning-rate schedules
utils/formatting.py     number formatting for logs and tables
reference/              seed-42 reference results
```

## License

MIT, see [LICENSE](LICENSE).
