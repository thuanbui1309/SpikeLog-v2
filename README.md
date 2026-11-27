# SpikeLog-v2

### Coupled Normalization–Sparsification for Integer-Only Spiking Self-Attention in Log Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org)
[![SpikingJelly](https://img.shields.io/badge/SNN-SpikingJelly-8a2be2.svg)](https://github.com/fangwei123456/spikingjelly)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper: Under Review](https://img.shields.io/badge/Neurocomputing-Under%20Review-orange.svg)](#citation)

Official implementation of **SpikeLog-v2**, a primarily integer-only spiking neural network for
log-based anomaly detection. SpikeLog-v2 replaces the recurrent LSTM decoder of the prior spiking
pipeline with **spike-driven self-attention (SDSA)**, extends integer-only execution across the full
attention block through **bit-shift power normalization (BSPN)**, and couples the normalization with
an **ℓ1-magnitude token-pruning** mechanism that offsets its quantization residual while lowering the
per-inference spike-operation count. Trained directly in a single stage — without knowledge
distillation or ANN-to-SNN conversion — it attains the highest F1 on four public log benchmarks at a
projected 45 nm CMOS energy of **1.944 µJ per inference, 211× below the most efficient ANN baseline**.

> **Paper status:** Submitted to *Neurocomputing* (Elsevier), under review as of July 2026.
> Please see [Citation](#citation) below.

<p align="center">
  <img src="assets/architecture.png" alt="SpikeLog-v2 architecture" width="100%">
</p>

---

## Highlights

- **Spike-driven self-attention** replaces the LSTM decoder for cross-event log modeling.
- **Bit-shift power normalization** extends integer-only execution to the full attention block.
- **ℓ1 token pruning** offsets the quantization residual and cuts spike operations.
- **Direct single-stage training** matches distillation and beats ANN-to-SNN conversion.
- **Highest F1** on four log benchmarks at **1.944 µJ**, 211× below the best ANN baseline.

## Contents

- [Results](#results) · [Method](#method) · [Repository structure](#repository-structure)
- [Installation](#installation) · [Datasets](#datasets) · [Reproducing the results](#reproducing-the-results)
- [Energy methodology](#energy-methodology) · [Data availability](#data-availability)
- [Citation](#citation) · [License](#license) · [Acknowledgements](#acknowledgements)

---

## Results

### Detection (F1, weakly supervised)

SpikeLog-v2 obtains the best F1 on all four benchmarks. Baseline metrics are transcribed from the
SpikeLog paper for a faithful comparison under the shared preprocessing pipeline.

| Method              |  BGL  | Spirit | Thunderbird | HDFS  |
|---------------------|:-----:|:------:|:-----------:|:-----:|
| DeepLog             | 0.274 | 0.177  |    0.003    | 0.600 |
| LogAnomaly          | 0.370 | 0.099  |    0.003    | 0.488 |
| LogRobust           | 0.810 | 0.605  |      –      | 0.561 |
| LogCNN              | 0.810 | 0.580  |      –      | 0.327 |
| NeuralLog           | 0.817 | 0.616  |      –      | 0.585 |
| PLELog              | 0.751 | 0.602  |    0.308    | 0.555 |
| SpikeLog            | 0.870 | 0.622  |    0.198    | 0.624 |
| **SpikeLog-v2 (ours)** | **0.963** | **0.828** | **0.963** | **0.834** |

Full Precision / Recall / Specificity tables are reported in the paper.

### Energy per inference

Energy is characterized in two complementary regimes (see [Energy methodology](#energy-methodology)).

| Method              | Type | Theoretical (µJ, 45 nm) | Raspberry Pi 4 (mJ) | Avg. power (W) | Latency (ms) |
|---------------------|:----:|:-----------------------:|:-------------------:|:--------------:|:------------:|
| DeepLog             | ANN  |          438.5          |        105.4        |      5.3       |     19.9     |
| LogAnomaly          | ANN  |          877.1          |        232.1        |      5.8       |     40.0     |
| LogRobust           | ANN  |          897.1          |        223.2        |      5.2       |     42.9     |
| LogCNN              | ANN  |          411.2          |         74.9        |      5.0       |     15.0     |
| NeuralLog           | ANN  |         1140.5          |         86.4        |      4.9       |     17.6     |
| PLELog              | ANN  |          665.6          |       1180.4        |      4.6       |    256.6     |
| SpikeLog            | SNN  |          2.313          |       1471.9        |      4.7       |    313.2     |
| **SpikeLog-v2 (ours)** | SNN | **1.944** | **105.6** | **3.6** | 29.3 |

Under 45 nm CMOS operation counting, SpikeLog-v2 is **211×** below the most efficient ANN baseline
(LogCNN) and **587×** below the Transformer-based NeuralLog. On the Raspberry Pi 4 it draws the lowest
average power of all methods and lowers per-inference energy **14×** relative to the SpikeLog baseline.

---

## Method

SpikeLog-v2 keeps the pairwise ordered-regression detection framework of SpikeLog and rebuilds its
sequence encoder around three coupled components:

- **Spike-Driven Self-Attention (SDSA)** — a stack of attention blocks (backbone adapted from
  SDT-V2) that expose cross-event dependencies using only integer accumulation, comparison, right
  bit-shift, and logical AND. Query/key/value spikes from LIF neurons are combined by AND-accumulate
  (Hamming similarity via `popcount`), removing softmax and floating-point inner products.
- **Bit-Shift Power Normalization (BSPN)** — a distribution-agnostic, integer-only normalization
  (adapted from Sorbet) that scales each token by its own ℓ1 magnitude through a bit-shift
  `b = round(log2(‖x‖₁ / d)), x ≫ b`, with the learnable scale folded to fixed point offline. This
  removes the non-deployable layer normalization needed to train the stack.
- **Dynamic Token Pruning** — an ℓ1-magnitude top-K selection (keep ratio ρ) inserted after each
  SDSA block. Because BSPN's rounding leaves a position-dependent quantization residual that is
  proportionally largest on low-ℓ1 tokens, pruning drops the least faithfully normalized positions,
  recovering accuracy while cutting the spike-operation count.

All three are trained **end-to-end in a single stage**. The RQ3 ablation shows that direct BSPN
matches or exceeds a distilled variant on every dataset, so no distillation or ANN-to-SNN conversion
is used in the final model.

---

## Repository structure

```
SpikeLog-v2/
├── setup.sh              # install deps + download + preprocess + generate embeddings
├── run.sh                # run experiments (wraps scripts/run_variant.py)
├── convert.sh            # post-training LN→neuromorphic calibration
├── visualize_attention.py
├── pyproject.toml        # dependencies (uv / pip), uv.lock pins exact versions
├── configs/
│   ├── base.yaml         # shared defaults
│   ├── datasets/         # hdfs / bgl / thunderbird / spirit
│   └── variants/         # s0–s3 + ablations (see below)
├── scripts/
│   ├── run_variant.py    # experiment orchestrator (preprocess → embed → train → predict)
│   └── convert_neuromorphic.py
├── src/
│   ├── data/             # download, Drain parsing, FastText+TF-IDF embedding, datasets
│   ├── models/           # sdsa, bspn, spike_transformer, spikenet, tdbn, conversion, factory
│   ├── training/         # train, predict, train_distill, train_convert
│   ├── utils/            # config merging, registry, logging
│   └── lava/             # optional energy profiler
└── results/              # checkpoints + detection results (git-ignored, created at runtime)
```

Configuration is composed by merging `base.yaml` + `datasets/<name>.yaml` + `variants/<id>.yaml`.

---

## Installation

Requires **Python ≥ 3.10**; `.python-version` selects Python 3.12 for the locked environment. The project uses [uv](https://github.com/astral-sh/uv) with a committed
`uv.lock` for fully reproducible environments; `pip` is supported as a fallback.

```bash
# uv (recommended — reproducible from uv.lock)
uv sync --locked --no-cache # core dependencies into ./.venv
uv sync --extra lava        # + optional Lava energy-profiling extras

# pip fallback
pip install -e .            # core dependencies
pip install -e ".[lava]"    # + optional Lava extras
```

Core dependencies: `torch`, `spikingjelly`, `scikit-learn`, `pandas`, `numpy`, `pyyaml`, `tqdm`,
`logparser3`, `gensim`, `matplotlib`. The `setup.sh` / `run.sh` wrappers auto-detect `uv`, so no
manual environment activation is needed.

---

## Datasets

Four public benchmarks use the parsed CSVs from [LogADEmpirical, Zenodo record 8115559](https://zenodo.org/records/8115559).
`setup.sh` downloads `preprocessed.zip` (671,284,710 bytes), verifies its published MD5
`0473f28dc5e87a8699771be47b128191`, and extracts only the selected dataset's structured CSV,
templates and (for HDFS) labels. The archive is shared across datasets. The configured
LogADEmpirical route does not download raw Loghub archives or run Drain.

| Dataset | Grouping | Input size | Original preferred ratio |
|---------|----------|------------|-------------------------|
| BGL | fixed window, 100 events | full parsed BGL, about 4.7M logs | 0.60 |
| Spirit | fixed window, 100 events | first 5M logs | 0.50 |
| Thunderbird | fixed window, 100 events | first 10M logs | 0.90 |
| HDFS | block ID, last 20 events | first 10M logs | 0.50 |

FastText 300-d vectors are downloaded once (~1 GB), then used with the existing template
TF-IDF embedding code. The shell wrappers cache them under `data/gensim`; set
`GENSIM_DATA_DIR` to use another location. Direct Python calls use gensim's default cache
unless that variable is set. Datasets and outputs are git-ignored.

---

## Revision runs: RQ2, RQ6, additional seeds and depth

The matrix is **180 runs**, 45 per dataset. Every configuration uses depths **2/4/6**
and seeds **42/1234/2026**:

| Purpose | Configuration per dataset/depth/seed | Runs |
|---------|--------------------------------------|------|
| RQ6 | BSPN + pruning, keep ratios 0.50/0.60/0.70/0.90 | 144 |
| RQ2 | LayerNorm SDSA without pruning (`s1_spikelog_sdsa`) | 36 |

All 180 runs use new `_bs128` IDs and batch size 128. Earlier batch-64 results remain
untouched and do not count as completed runs in this new campaign.
The preferred ratio in the dataset table controls ordering only. Pruned models prune after
all blocks. RQ3 and the energy/mechanism-control studies are outside this extension.
Except for batch size, source training settings are retained: BSPN up to 80 epochs/clip 1, LayerNorm
up to 50 epochs/clip 5. These are method configurations, not a normalization-only control.

```bash
bash run.sh --revision --dry-run          # inspect all 180; no data download or training
bash setup.sh bgl --smoke                 # first 200k real rows, separate processed directory
bash run.sh --revision --dataset bgl --smoke

# Full runs, one dataset at a time (45 runs per command)
bash setup.sh bgl
bash run.sh --revision --dataset bgl
# Repeat with spirit, thunderbird, then hdfs after checking free space.
```

Smoke runs use 2 epochs × at most 2 batches, batch size 8, at most 16 test samples and
2 comparisons. They use `data/smoke/200000/<dataset>` and `smoke_rev_...` result IDs.
The initial smoke still downloads the source ZIP and real FastText vectors. Smoke metrics
are pipeline checks, not research results. Very short prefixes can lack one class;
training rejects empty reference pools rather than manufacturing samples.

Full results use `results/<dataset>/rev_n<depth>_seed<seed>_kr<ratio>_bs128/` for pruning and
`results/<dataset>/rev_ln_n<depth>_seed<seed>_bs128/` for LayerNorm.
Rerunning `bash run.sh --revision` skips every ID marked completed in the registry and
resumes other direct-training runs from their last committed epoch. The checkpoint includes
model, optimizer, scheduler, RNG, best weights and history. An interrupted epoch is repeated;
completed training proceeds directly to prediction. Old partial runs without this new state
restart at epoch 1. Keep the results registry and checkpoint files. Config/data mismatches
fail explicitly. `--force` explicitly starts fresh and overwrites selected run artifacts.
**Do not use `--pending` for this revision campaign:** it selects historical variants too.

Each new run records merged config, training seed, source/data hashes, package versions,
initial-parameter hash, per-block gradient norms before clipping, nonfinite batch counts,
epoch duration and peak allocated CUDA memory. Nonfinite batches fail revision runs.
See [the revision runbook](docs/revision-runs.md) for storage and verification details.

The existing split, MSE objective, batch padding, training-loss checkpoint selection and
**test-label threshold optimization** are retained. There is no held-out validation set
in this protocol. The new runs do not resolve that evaluation limitation. Each depth has three configured
training seeds; historical runs are not counted toward these three. No new energy measurement is enabled.

---

## Reproducing the results

```bash
# 1. Prepare data + embeddings (all datasets, or name a subset)
bash setup.sh                       # hdfs bgl thunderbird spirit
bash setup.sh bgl                   # BGL only

# 2. Run experiments
bash run.sh --list                              # status of every (variant × dataset)
bash run.sh --pending                           # run all not-yet-completed variants, all datasets
bash run.sh --pending --dataset bgl             # pending for BGL only
bash run.sh s3_spikelog_pruned --dataset bgl    # a single variant on one dataset
bash run.sh s3_spikelog_pruned --dataset bgl --force        # re-run even if completed
bash run.sh s2_spikelog_bspn  --dataset bgl --force --lava  # re-run + Lava energy profiling
```

Each run performs preprocess → embed → train → predict, writing checkpoints and detection results to
`results/<dataset>/<variant>/` and tracking status in `results/<dataset>/registry.json`.

### Variants

| Variant ID              | Description                                                        |
|-------------------------|-------------------------------------------------------------------|
| `s0_spikelog_baseline`  | Original SpikeLog (LIF stack + LSTM) — reproduces the TKDE 2024 baseline |
| `s1_spikelog_sdsa`      | SDSA + LayerNorm — ablation isolating the attention effect         |
| `s2_spikelog_bspn`      | SDSA + BSPN — fully integer-only attention block                   |
| `s3_spikelog_pruned`    | SDSA + BSPN + token pruning — **primary model**                    |
| `s3_kr050 … s3_kr100`   | Keep-ratio sweep (ρ = 0.50 … 1.00) for the pruning study           |
| `s2_tdbn_kd`            | SDSA + tdBN with knowledge distillation (ablation; requires `s1`)  |
| `abl_direct_tdbn`       | Direct tdBN training, no distillation (ablation)                   |
| `abl_finetune_tdbn`     | Fine-tune `s1` with LN→tdBN (ablation; requires `s1`)              |
| `abl_kd_bspn`           | BSPN student distilled from `s1` (ablation; requires `s1`)         |
| `abl_posttraining`      | Post-training LN→fixed-affine conversion, no training (ablation)   |

`--pending` resolves dependencies automatically, so distillation/conversion variants that build on
`s1_spikelog_sdsa` are scheduled after it.

---

## Energy methodology

Energy is reported in two complementary regimes, treated as bounds rather than corroborating
measurements:

1. **Theoretical (45 nm CMOS operation counting)** — analytic estimate from instrumented operation
   counts using Horowitz per-operation energy: ANN `E = N_op · e_MAC` (`e_MAC = 4.6 pJ`), SNN
   `E = N_op · r · e_AC` (`e_AC = 0.9 pJ`, a conservative upper bound for the integer-only datapath).
   This characterizes the energy attainable once the architecture is mapped onto spike-routing
   hardware (the 211× margin).
2. **Raspberry Pi 4 (Model B) measurement** — 1,000 forward passes per model, whole-board power via a
   USB in-line meter at 1 Hz; per-inference energy = sustained average power × mean latency.

> The Raspberry Pi 4 is a synchronous CPU that simulates spiking in software, so the asymptotic
> advantage is not realized on that substrate. **No neuromorphic hardware (Loihi / Lava) measurement
> was performed** — direct neuromorphic deployment is left as future work, and the `--lava` path is a
> profiling stub disabled by default.

---

## Data availability

The four benchmarks (HDFS, BGL, Thunderbird, Spirit) are publicly available. This code downloads the
raw logs from the loghub collection (Zenodo record `3227177`) and parses them locally; the same
datasets are also redistributed in pre-parsed form by **LogADEmpirical** (Zenodo record `8115559`),
which is the provenance referenced in the paper. No new data were generated. Downloaded and processed
artifacts are git-ignored and fully regenerable via `setup.sh`.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{bui2026spikelogv2,
  title   = {SpikeLog-v2: Coupled Normalization--Sparsification for Integer-Only
             Spiking Self-Attention in Log Anomaly Detection},
  author  = {Bui, Thuan and Vu, Tung and Mai, Duc-Tho},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

This work was supported by Swinburne University of Technology. SpikeLog-v2 builds on
[SpikeLog](https://doi.org/10.1109/TKDE.2024.3391030) (detection framework),
[SDT-V2](https://github.com/BICLab/Spike-Driven-Transformer-V2) (spike-driven attention),
[Sorbet](https://arxiv.org/abs/2409.15298) (bit-shift normalization), and
[SpikingJelly](https://github.com/fangwei123456/spikingjelly) (SNN training framework).
