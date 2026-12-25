# TAFTF

**Time-Anchored Federated Tensor Factorization with Decoys**

TAFTF learns weights in a sparse source × target × time tensor. The model centers time factors at one, fixes the support of each client's uploads, and scores clients on time slots before aggregating sparse target updates.

This repository includes the original C++17 engines, analysis and plotting scripts, aggregate results, and 20 validation-selected **server checkpoints** for four networks and five folds. The manuscript and archived code use the earlier name **AnchorShield-FT**. Identifiers such as `main_anchorshield` are unchanged so that the code, split checksums and experiment records can be compared directly.

## Quick start

Use Python 3.11 or later. For a single checkpoint, open [checkpoints](checkpoints/), select the desired NPZ file and download the raw file. For all checkpoints and the verification tools, use the commands below.

```sh
git clone https://github.com/TAFTF-Research/TAFTF.git
cd TAFTF
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_release.py
python scripts/test_shared.py
```

The verifier works offline with NumPy installed. It checks all 20 files, the parameter names and shapes, slot centering, the scoring equation, the engine sources and the split manifest. It matches the seeds, selected rounds and recorded validation scores to `results/runs.csv`. No dataset download is needed for these checks.

## What the checkpoints contain

| Network | Files in [checkpoints](checkpoints/) | Target IDs | Time slots |
|---|---|---:|---:|
| Yelp | `yelp_f0.npz` … `yelp_f4.npz` | 14,437 | 8 |
| CDs | `cds_f0.npz` … `cds_f4.npz` | 18,261 | 8 |
| Network6a | `net6a_f0.npz` … `net6a_f4.npz` | 17,368 | 7 |
| Network7a | `net7a_f0.npz` … `net7a_f4.npz` | 5,699 | 20 |

Each file is a NumPy archive of seven float64 arrays loaded with `allow_pickle=False`. IDs start at one. Row zero is reserved in every indexed array. The rank is 20.

| Key | Meaning | Shape |
|---|---|---|
| `mu` | Mean of training weights | scalar |
| `S` | Target factors | (targets + 1, 20) |
| `b` | Target biases | (targets + 1,) |
| `tau` | Time factor deviations from one | (slots + 1, 20) |
| `P`, `Q` | Source–slot and target–slot factors | (slots + 1, 20) each |
| `c` | Time biases | (slots + 1,) |

The files omit client factors and biases, interaction records, decoy assignments, and optimizer state. They support inspection and scoring with the **matching local state**. They cannot reconstruct a client's predictions in isolation or resume an interrupted training run. The protocol makes no formal differential privacy guarantee.

```python
from scripts.shared_checkpoint import load_shared, predict

shared = load_shared("net6a", 0)
print(shared["S"].shape, shared["tau"].shape)
# When the corresponding client has its local parameters u_i and a_i:
# score = predict(shared, target=j, slot=k, client_factor=u_i, client_bias=a_i)
```

For a client with local factor `u` and bias `a`, `predict` computes the unclipped score

```text
mu + a + b[j] + c[k] + dot(u * S[j], 1 + tau[k]) + dot(u, P[k]) + dot(S[j], Q[k]).
```

### Provenance

The original training jobs retained the best model in memory and wrote metrics. For this release we **regenerated** the shared arrays in CPU runs using the registered train and validation files. Each run used seed `42 + fold`, validation RMSE for selection and the original 140-round limit. The exporter checked the split files against the existing SHA-256 records before training. It reloaded the shared arrays and reevaluated the validation set with private state still in memory, then checked the selected round, validation RMSE and MAE against the archived record. The regenerated files were never scored on the sealed test folds.

[The manifest](checkpoints/manifest.json) lists the validation results and checksums by file. Agreement is at the precision of the original records. No original weight files are available for a bitwise comparison. Published test results come from the archived experiment records.

## Rebuilding weights

Follow [the dataset and split instructions](REPRODUCIBILITY.md#c-fresh-splits) with the [public FLFT data](https://github.com/wudi1989/FLFT). Keep the prepared data outside the repository. On a little-endian Linux machine with GCC and NumPy, replace `/path/to/work/data/dev` with the prepared development folder.

```sh
mkdir -p build
python scripts/export_shared.py build build/exporter
python scripts/export_shared.py run build/exporter /path/to/work/data/dev build/shared net6a 0
```

Repeat the last command for `yelp`, `cds`, `net6a` and `net7a` with fold indices 0 through 4. The exporter refuses to overwrite an existing file or to publish an export whose validation metrics differ at recorded precision. The original training source is unchanged. The build command creates an instrumented temporary copy, disables test input, and enables server-only export. Reproduction was checked with GCC 11.4 or 13.3 and NumPy 2.4.6. Native compiler flags, math libraries and architecture can change floating-point results.

## Results and figures

```sh
python scripts/make_tables.py tables
python scripts/make_figdata.py
sh figures/build_figures.sh
```

The first two commands use the Python standard library. Rebuilding the five vector figures requires pdfLaTeX, TikZ, pgfplots and the font packages specified in `figures/figstyle.tex`. The rendered PDFs are included in [figures](figures/).

[Reproduction notes](REPRODUCIBILITY.md) distinguish the 748 planned runs, 100 reference runs, simplified comparators, and externally reported FLFT numbers. They also describe the timing scope and optional manuscript checks. The raw datasets, client state and internal run logs are excluded.
