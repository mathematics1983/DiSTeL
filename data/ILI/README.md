# `ILI/` — Influenza-Like Illness (US CDC)

| file | granularity | time steps | columns |
|---|---|---:|---|
| `national_illness.csv.gz` | 1 week | 966 | `date, % WEIGHTED ILI, %UNWEIGHTED ILI, AGE 0-4, AGE 5-24, ILITOTAL, NUM. OF PROVIDERS, OT` |

Weekly influenza-like-illness surveillance reported by the US Centers for Disease
Control and Prevention, 2002-01-01 to 2020-06-30.

Source: <https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html>, distributed
as `national_illness.csv` in the dataset bundle linked from
<https://github.com/thuml/Autoformer> (the bundle used by Zeng et al., 2023,
<https://github.com/cure-lab/LTSF-Linear>). The file here is that CSV, gzipped;
`data/data_loader.py` reads it directly, and an uncompressed
`national_illness.csv` placed next to it takes precedence.

## Split protocol

`data/data_loader.py::load_ili` reproduces `Dataset_Custom` of Autoformer: a
chronological **70 / 10 / 20** split in raw time steps (676 / 97 / 193 weeks),
the target column `OT` moved last, a z-score scaler fitted on the training block
only, and validation/test blocks that start `seq_len` steps *before* their first
target, so no window is lost at a split boundary.
