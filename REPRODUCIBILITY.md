# Reproducing TAFTF results

These instructions accompany [TAFTF: Time-Anchored Federated Tensor Factorization With Decoys and Poisoning Defense](README.md).

The TAFTF engine is stored in `engines/anchorshield_ft.cpp`. The run identifier `main_anchorshield` selects the 20 clean TAFTF runs in `results/runs.csv`. The archived filenames and identifiers preserve the link between the source checksums, run records, and [shared checkpoints](checkpoints/manifest.json).

## Contents
- `engines/anchorshield_ft.cpp`: protocol, ablation switches, poisoning attacks, and leakage audits.
- `engines/flft_baseline.cpp`: C++ version of FLFT (`--na 0`: without the output activation). Model, update order, and initialization follow the released Java code; step sizes follow the paper. It is not a port with identical behavior, see "FLFT: four kinds of evidence" below.
- `engines/fed_baselines.cpp`: simplified comparators. `fedmf` is a static matrix factorization without encryption, `dp_flft` a three-way factorization with Gaussian noise, `fedrecpp` zero-residual filling without denoising clients, `flft_med`, `flft_cwtm`, `flft_clip` robust rules on hybrid filling.
- `results/runs.csv`: all 748 planned runs, one row each. `diverged` means that no validation round was finite (14 runs). 23 attacked FLFT runs end with a non-finite validation error, shown by an empty `rms_trilinear`; 9 of them are scored at an earlier round.
- `results/reference_runs.csv`: 100 runs of the C++ program for FLFT that enter no held-out result, in several variants (filling ratio, rank, activation, pooled training, attack). 48 (`up_*`, `rank_*`, `cent_*`) use the original split and select on its test file. 52 (`dev0_*`) use the training and validation links of fold 0; 36 of them are under attack. An empty `rms_trilinear` marks a run that ends with non-finite values (20, all under attack); `best_round` 0 with a score of 1e18 marks one without any finite round (6 of the 20).
- `results/published_flft.json`: numbers transcribed from the FLFT paper (external, not re-run).
- `results/efficiency.json`: timing on one core over rounds 1-20. FLFT refines a local copy only after round 20, so these are its warm-up rounds. The paper divides `total_20r_sec` by 20 and rounds once; `sec_per_round` is already rounded. The byte counts in it describe one client of average degree and are not used in the paper.
- `results/client_statistics.json`: per network, upload from a traffic model averaged over all clients of fold 0, error of guessing the training mean, and the oriented AUC expected without leakage for exchangeable scores without ties (aggregates only). The guess is given for three cohorts, because the inversion audits use different clients: ours (`rmse`, `mae`, `rmse_fold0`), the FLFT draws (`rmse_flft_draws`, reconstructed from the seeds; the engine logs no client IDs), and the static audit (`rmse_static_fold0`).
- `results/audit_rounds.csv`: one-round AUCs at every audited round (5, 30, 80, and the last) of the two main methods.
- `results/numerical_checks.json`, `results/test_plan.json`, `results/splits_manifest.json`.
- `results/recurrence.json`: counts of distinct ordered source-target pairs by number of slots on the complete networks. The recurrence column of the network table is `recurring_pairs / pairs` (aggregates only).
- `scripts/`: generators and checkers (path A), numerical checks (B), split preparation, recurrence counts, and client statistics (C), benchmark (E).
- `figures/`: TikZ/pgfplots sources (editable vector), plotted data, and PDFs.

The engine sources are byte-identical to those executed; their SHA-256 values are in `results/test_plan.json`. Comments and option names inside them predate the paper and use other terms:

| Option | Paper |
|---|---|
| `--anchor`, `--anova`, `--eb_ridge` | temporal anchor, pairwise slot terms, degree-scaled ridge |
| `--cover_mode 2`, `--harm_period` | fixed support with zero-sum decoys, period P |
| `--use_ema` | block averaging |
| `--byz_def 2` | full server defense: caps, client scores on dense slots, removal, small-bucket rule, adaptive trimming |
| `--byz_def 0` | plain averaging without any of these (run names with `_nodef`) |
| `--byz_def 1` | caps and fixed trimming, no client scores (`ab_fixed_cwtm`) |
| `--dp_sigma` | relative noise scale sigma; **not** a differential privacy guarantee. It also sets the server cap (1 + 4 sigma) x weight range + 0.5 |

## FLFT: four kinds of evidence

| | Hybrid filling predicts | Stops | Reports |
|---|---|---|---|
| FLFT paper | after round 0.1 N = 20 | after at most N = 200 rounds | five-fold means |
| Released Java code | from the 21st client draw of every round, because `train` receives the draw number | after 5 rounds without progress on the test file, at most 199 rounds | lowest RMSE and lowest MAE, each from its own round |
| C++, 48 runs on the original split | after round 20, in the variants with filling | after 200 rounds | RMSE and MAE of the round with the lowest test RMSE |
| C++, held-out runs | after round 20 | after 25 rounds without progress on validation links, at most 200 | held-out RMSE and MAE of the round with the lowest validation RMSE |

`--bug_iter 1` would switch the filling by draw number, as in the Java code. No run here uses it. Virtual entries are drawn by rejection in C++ and by shuffling all free cells in Java, from the same uniform law. Learning rates are those of the FLFT paper. The paper gives only a grid for the penalties, so ours follow the names of the released log files, and the default of the released code for the bias penalty on Network6a and Network7a.

## Which path do you need?

| Path | Purpose | Needs | Touches held-out data |
|---|---|---|---|
| A | Rebuild and check every table and figure from this archive | Python 3 (standard library), pdfLaTeX | no |
| B | Repeat the double-precision checks | numpy, scipy | no |
| C | Prepare splits and recount recurrence from the public network files | numpy, the public files | writes and seals new ones |
| D | Train and evaluate | C, a C++17 compiler | only if you unseal them yourself |
| E | Repeat the timing benchmark | C and D binaries, Linux with `taskset` | no |

Paths C to E are optional. The paper's tables and figures follow from path A alone.

### A. Archive only
Run from the repository root. The first three commands are self-contained. The three optional manuscript comparisons require the matching unflattened TAFTF sources in `MS/` (`main.tex`, `supplement.tex`, and `tables/` including `facts.json`). The manuscript sources are distributed separately.
```sh
python3 scripts/make_tables.py tables                       # table bodies; compare with MS/tables
python3 scripts/make_figdata.py                             # figures/data/*.dat
sh figures/build_figures.sh                                 # figures/*.pdf from TikZ/pgfplots
python3 scripts/check_values.py MS/main.tex MS/tables       # tables, statements, inequalities, and every decimal
python3 scripts/check_definitions.py MS/main.tex MS/tables  # what each column means: run, field, folds, average, by position; axis, shape, and finite values of all plot data
python3 scripts/test_checks.py MS/main.tex MS/tables        # 56 corruptions must be rejected
```
`results/runs.csv` is a table extracted from the per-run result files by `scripts/collect_runs.py`. The per-run files, training logs, and data are not in this archive.
In that table, `ta_mia_auc` (mean/energy) and `lag1_mia_auc` average `max(AUC, 1 - AUC)` over clients. The direction uses the true labels, so they measure separability in retrospect and exceed 0.5 on average even for exchangeable entries. `auc_worst` is also label-oriented: for each client it takes the largest value over the four one-round statistics and both directions; the paper does not use it. All other AUC columns use a fixed direction. Run names starting with `ab_` are ablation switches; each changes several tied settings (supplement, Section S8). In `ab_naive_hf`, decoy residuals are zero only after round 20.

### B. Numerical checks
```sh
python3 scripts/numerical_checks.py OUT.json                # compare with results/numerical_checks.json
```
Reproduced with Python 3.11.1, NumPy 2.4.6, and SciPy 1.17.1.

### C. Fresh splits
The networks are not redistributed; they are available from the [public FLFT repository](https://github.com/wudi1989/FLFT). Unpack them so that `SOURCE/upstream/extracted/FedLFT_SGD/Data/` exists.
```sh
python3 scripts/prepare_splits.py SOURCE NEW_WORK_DIR
python3 scripts/recurrence.py SOURCE                        # only reads; must equal results/recurrence.json
python3 scripts/client_statistics.py NEW_WORK_DIR           # only reads training files; must equal results/client_statistics.json
```
`NEW_WORK_DIR` must not exist, not even as a link. The script checks everything first, only reads `SOURCE`, and never replaces, unlocks, or re-permissions an existing file. Tested with Python 3.9.6 and NumPy 2.0.2. With the public files, compare `data/splits_manifest.json` with `results/splits_manifest.json`. Splits are drawn per client over links (about 72/8/20 %). ID ranges and weight extrema in the file headers come from the complete data before splitting.

### D. Training and protected evaluation

For the exported snapshots, follow [the validation-only workflow](README.md#rebuilding-weights). The example below runs the original engine for fold 0 and writes metrics only.
```sh
g++ -O3 -march=native -std=c++17 -funroll-loops engines/anchorshield_ft.cpp -o anchorshield_ft
./anchorshield_ft --train T.bin --val V.bin --json_out out.json \
  --rank 20 --rounds 140 --patience 68 --seed 42 --deg_norm 1 --c_f 0.18 --prior_b 5 --reg_gamma 0.75 \
  --loss_mode 1 --huber_d 1.8 --cover_mode 2 --rho 1 --harm_period 32 --avg_start 12 --dp_sigma 0.22 \
  --byz_def 2 --trust_thr 3.8 --trim_clean 0 --trim_max 0.38 --lr_u 0.06 --lr_s 0.08 --lr_t 0.03 --lr_b 0.09 \
  --mom 0.3 --lr_decay 0.995 --audit_mia 1 --audit_dlg 1
```
`T.bin` and `V.bin` stand for `fold_0_train.bin` and `fold_0_val.bin` in a single network directory under `data/dev`. The registered seed for fold k is 42 + k. The held-out files in `data/sealed` are written without any permissions. Granting access is a deliberate step for one final evaluation: add `--test H.bin` only then, and choose all settings on `V.bin` before.

### E. Timing benchmark (Linux)
`scripts/bench_efficiency.py` runs in a working directory from path C that also contains `bin/flft_baseline_opt` and `bin/anchorshield_ft_v8`. It uses development files only and refuses to replace an existing `efficiency.json`. Its byte counts are computed, not measured.
