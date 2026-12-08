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

The approved campaign trains **156 new runs, 39 per dataset**, at **batch 64**. Together
with **24 retained historical N2/seed 42 results**, this provides 180 results:

| Purpose | Configuration | Historical results | New training runs |
|---------|---------------|--------------------|-------------------|
| RQ1/RQ6 | N2, BSPN, ratios 0.50/0.60/0.70/0.90; add seeds1234/2026 | 16 | 32 |
| RQ2 | N2, LayerNorm without pruning; add seeds1234/2026 | 4 | 8 |
| Depth comment | N4/N6, BSPN, all four ratios; seeds 42/1234/2026 | 0 | 96 |
| RQ6 reference | N2, BSPN without pruning; add seeds1234/2026 | 4 | 8 |
| Pruning control | N2, BSPN + random selection; three seeds at selected ratio | 0 | 12 |
| Total | Four datasets | 24 | 156 |

All depths sweep ratios 0.50/0.60/0.70/0.90, pruning after every block. Historical
preferred ratios only determine the original sweep order. All original 136 jobs run first,
then the 20 additional controls. Random pruning uses KR **0.60 for BGL, 0.50 for HDFS,
Spirit and Thunderbird**, selected by the observed three-seed mean F1 at N2. These are
fixed control configurations, not a claim of validation-set selection.

Random and L1 use the same s3 training recipe, changing only token selection and its
isolated mask RNG. Random selection is uniform among nonzero tokens, retaining the same
active-token budget as L1 for a given input. It runs during training and inference.
The eight no-pruning jobs inherit the original s2 recipe to extend the historical BSPN
reference. They are not a pure pruning-only ablation against s3: s2 retains up to50epochs
and clip5, while s3 retains up to80epochs and clip1; dataset patience remains unchanged.
No deep LayerNorm runs are scheduled. RQ3 and energy experiments remain outside this expansion.

The retained metrics and original artifact hashes are tracked in
[`reproduction/historical-seed42.json`](reproduction/historical-seed42.json), outside
`results/`. Deleting server outputs does not delete this snapshot. Historical full
checkpoints/logs remain in the research backup; the snapshot does not recreate them.
Seed42 is inferred from historical training code, not embedded checkpoint metadata.
These are reused historical results, not newly trained replicas.

```bash
git pull --ff-only origin main
bash run.sh --revision --dry-run  # exactly 156 lines, or 39 with --dataset bgl
bash run.sh --revision            # sequential; all four datasets already prepared

# If data is not prepared, or storage requires one dataset at a time:
bash setup.sh bgl
bash run.sh --revision --dataset bgl
# Repeat with spirit, thunderbird, hdfs.
```

Setup need not be repeated when processed data and embeddings are intact. Keep `data/`
and `.venv/` when starting with an empty `results/`. New IDs end in `_bs64`, distinct
from earlier unsuffixed batch 64 and `_bs128` runs. Running the same command again skips
completed IDs and resumes incomplete runs from the last committed epoch; a partially
completed epoch repeats. Checkpoints include optimizer, scheduler, RNG, model and history.
The original 136 IDs and effective configurations are unchanged. Added IDs are
`rev_bspn_n2_seed<seed>_noprune_bs64` and
`rev_random_n2_seed<seed>_kr<ratio>_bs64`; random mask RNG is also saved for resume.
Do not delete existing results or use `--force` for continuation; avoid `--pending`,
which includes historical variants outside this campaign.

For bounded local pipeline checks, prepare `bash setup.sh bgl --smoke`, then run
`bash run.sh --revision --dataset bgl --smoke`. Smoke uses separate data/results,
first200k lines (Thunderbird first1M to include anomalies), batch8, two epochs × two
batches and up to16 test samples. Its metrics are not research
results. Smoke does not prove convergence or full-data capacity.

Each new run saves effective configuration, source/data hashes, seed, package/GPU details,
per-block gradient statistics and checkpoint state. Legacy split, MSE, padding, training-loss
checkpoint selection and test-label threshold optimization are retained. Historical results
and new runs must be identified separately when reporting mean and sample standard deviation
across the three seeds. The historical reproduction probe is optional diagnosis, not a
prerequisite to this campaign. See [the runbook](docs/revision-runs.md).

---

## N4 controls and result snapshots

The separate 36-run N4 control campaign uses two workers by default, completing
all nine jobs of each dataset before moving Spirit → BGL → Thunderbird → HDFS.
S1 and S2 load their original source recipes and only extend the backbone to 4 blocks.
They use new `ctrl_n4_s1_*` / `ctrl_n4_s2_*` IDs. Random configurations and IDs
remain unchanged. On launch, superseded S3-derived unpruned controls are moved to
`results/_archive/n4-s3-recipe-v1/`, with registry metadata preserved. Reports
exclude those obsolete IDs. No artifacts are deleted. Workers reuse completed
random/corrected results and resume their incomplete epoch checkpoints.
Stop any old runner before switching to the parallel launcher.

```bash
bash run.sh --depth4-controls --workers 2  # configurable; use 1 for sequential
bash run.sh --monitor-runs               # live worker epochs/batches; refresh every 2s
bash run.sh --report-results             # all available full results + N4/N6 status
bash run.sh --report-results --scope n4   # N4 controls + existing N4 L1 sweep
bash run.sh --report-results | tee "results-report-$(date +%Y%m%d_%H%M%S).txt"
```

Reports are read-only, separate historical/smoke evidence, and show missing results
explicitly. A failed job stops further dispatch; active jobs finish before exit.
Worker count does not guarantee available GPU/host memory or linear speedup.
See [the runbook](docs/revision-runs.md#parallel-n4-queue-and-terminal-result-report).

---

## N6 controls

Run 36 additional controls, preserving original S1/S2 recipes at six SDSA blocks
and S3 random pruning. Seeds: 42/1234/2026; batch64. Dataset order:
Spirit → BGL → Thunderbird → HDFS. Random KR: .70/.70/.90/.60 respectively.
Existing L1 N6 results are reused. N6 uses separate IDs, skips completed jobs,
resumes checkpoints, and leaves previous artifacts untouched. Default: one worker.

```bash
bash run.sh --depth6-controls --dry-run
bash run.sh --depth6-controls --workers 1
bash run.sh --monitor-runs --depth 6
bash run.sh --report-results --scope n6
```

S1/S2 retain their original 50-epoch recipe; random retains S3's 80-epoch recipe.
Interpret this as an original-recipe comparison, not an isolated pruning ablation.
Full prediction needs more memory than reduced smoke; worker count is configurable.
See [N6 runbook](docs/revision-runs.md#n6-controls-36-additional-runs).

---

## Active campaign: Table 5 without distillation (40 jobs)

Compare post-training conversion, fine-tuned conversion and Direct BSPN.
**24 N4 jobs +16 N2 jobs** remain: 20 conversion/evaluation jobs (no training)
and 20 fine-tunes (up to 30 epochs). N4 uses seeds42/1234/2026; N2 adds only
seeds1234/2026. Direct BSPN reuses S2 results. No new controls or N6 jobs.

Distillation is excluded from the active queue and its three-row comparison.
Its completed, failed and interrupted artifacts remain intact for historical
inspection (`--report-results --scope all`). No retained run ID, training recipe,
checkpoint selection or legacy test-label threshold protocol changes. Completed
retained jobs skip; interrupted retained jobs resume. Of 20 omitted KD jobs
(12 N4 +8 N2), only work not already completed saves further compute.

**Ctrl+C the old launcher and wait for its shell prompt before pulling this
update.** Its in-memory job list/child indexes belong to the old 60-job plan.
Then run:

```bash
git pull --ff-only origin main
bash run.sh --table5-40 --check-sources &&
bash run.sh --table5-40 --workers 1
```

The old `--table5-60` command is now an alias for this reduced 40-job plan.
Its monitor/report aliases also count only the retained jobs. The historical
`--table5`, `--additional108` and `--normalization-controls` scopes are unchanged
and still include distillation; do not use them to resume this active campaign.

```bash
bash run.sh --monitor-runs --campaign table5-40
bash run.sh --report-results --scope table5-40 \
  | tee "table5-n2-n4-$(date +%Y%m%d_%H%M%S).txt"
```

Each dataset has 10 jobs (6 N4 +4 N2). Order remains Spirit → BGL → Thunderbird
→ HDFS; pending N4 jobs precede N2 within a dataset. The report shows N2 and N4
separately, with seed42/1234/2026 and sample SD. N2 seed42 uses historical
`abl_posttraining` and `abl_finetune_tdbn` result folders, with historical seed
provenance marked. Direct BSPN uses `s2_spikelog_bspn` (historical N2 seed42),
`rev_bspn_n2_seed*_noprune_bs64` (N2 new seeds), and `ctrl_n4_s2_seed*_bs64`.
Supporting rows are outside the 40-job denominator. Missing results remain NA.

Matching completed S1 checkpoints are still required: `rev_ln_n2_seed*_bs64`
and `ctrl_n4_s1_seed*_bs64`. Preflight checks config, data and checkpoint hashes;
it never trains missing sources. Server artifact availability must be checked
on the server. The optional `--wait-for-current` remains available for already
updated launchers; Ctrl+C while waiting does not signal another queue.

---

## Historical Table 5 N4 and N6 campaign (72 jobs, superseded)

This superseded scope excluded N6 controls. Across four datasets and three seeds:

| Table 5 row | N4 | N6 | New jobs |
|---|---:|---:|---:|
| Post-training conversion + evaluation | 12 | 12 | 24 (no training) |
| Fine-tuned conversion | 12 | 12 | 24 (up to 30 epochs) |
| BSPN + distillation | 12 | 12 | 24 (up to 80 epochs) |
| Direct BSPN | reuse S2 | reuse S2 | 0 |

That is **48 jobs with training and 24 conversion/evaluation jobs**. Each pending
job requires a completed, compatible S1 checkpoint at its own dataset, seed and
depth. Missing N6 sources block startup; this command never trains missing S1/S2
or random controls. Missing Direct S2 results appear as NA in the report and do
not block other Table 5 jobs.

Stop the old 108-job launcher with Ctrl+C first. Existing artifacts are retained;
completed Table 5 IDs skip and interrupted jobs resume. Use **--table5**, not
--additional72 (the latter is an older, different 72-job plan including controls).

```bash
bash run.sh --table5 --dry-run
# Read-only: list all invalid/missing sources for pending jobs; no training.
bash run.sh --table5 --check-sources
# Run only after source checks pass:
bash run.sh --table5 --workers 1
# Separate terminal:
bash run.sh --monitor-runs --campaign table5
bash run.sh --report-results --scope table5 \
  | tee "table5-results-$(date +%Y%m%d_%H%M%S).txt"
```

Order: Spirit → BGL → Thunderbird → HDFS, 18 jobs per dataset (9 N4 + 9 N6).
Concurrency defaults to one and is configurable. Training/evaluation recipes,
checkpoint selection and legacy test-label threshold optimization are unchanged.
This scope change does not change prediction memory requirements. If N6 sources
are unavailable, the existing `--normalization-controls` command runs only the
36 N4 jobs using N4 sources; it does not produce N6 results.

---

## Historical combined 72-job campaign

Extend the N6 controls with the existing Table 5 normalization recipes at N4:
36 N6 controls + 12 post-training conversions + 12 tdBN fine-tunes + 12 BSPN
student distillations. This is **60 training jobs and 12 conversion/evaluation jobs**.
Reuse the 12 completed original S1 N4 checkpoints, matched by dataset and seed;
reuse the 12 original S2 N4 results for Direct BSPN in the report.
These reused experiments are not included in the 72 new jobs.

Each dataset runs its nine N6 controls followed by nine N4 normalization jobs,
then advances to the next dataset: Spirit → BGL → Thunderbird → HDFS.
Default concurrency: one worker, configurable. Pending dependencies are checked
before dispatch; a missing or incompatible S1 checkpoint stops the queue.
No source checkpoint is trained automatically or overwritten.

```bash
bash run.sh --additional72 --dry-run
bash run.sh --additional72 --workers 1
# Separate terminal:
bash run.sh --monitor-runs --campaign additional72
bash run.sh --report-results --scope additional72
bash run.sh --report-results --scope additional72 | tee "additional72-results-$(date +%Y%m%d_%H%M%S).txt"
```

Rerun the same command to skip completed jobs and resume committed epochs.
To run only the 36 N4 normalization jobs, use `--normalization-controls`;
monitor with `--campaign normalization`, report with `--scope normalization`.
See [72-job runbook](docs/revision-runs.md#additional-72-jobs-n6-controls--n4-table-5)
for exact recipes, dependency validation and verification evidence.

---

## Historical combined 108-job campaign (not the active scope)

The full extension is **108 jobs**, not 108 additional to the 72 above:
36 N6 controls + 24 post-training conversions + 24 fine-tunes + 24 distillations.
Thus 84 jobs have a training loop and 24 only convert/evaluate. All 72 previous
IDs are reused, so completed jobs skip and interrupted jobs resume.

Per dataset: finish nine N6 controls, then run nine N4 and nine N6 normalization
jobs. This barrier makes matching N6 S1 sources available before conversion/KD.
The four datasets remain Spirit → BGL → Thunderbird → HDFS. Reuse the existing
S1 N4 sources; each Table 5 depth reports its own S2 results as Direct BSPN.
Default one worker, configurable; no original artifacts are overwritten.

```bash
bash run.sh --additional108 --dry-run
bash run.sh --additional108 --workers 1
# Separate terminal:
bash run.sh --monitor-runs --campaign additional108
bash run.sh --report-results --scope additional108 \
  | tee "additional108-results-$(date +%Y%m%d_%H%M%S).txt"
# Only Table 5 N6, after S1 N6 checkpoints are completed:
bash run.sh --normalization-controls --depth 6 --workers 1
bash run.sh --monitor-runs --campaign normalization --depth 6
bash run.sh --report-results --scope normalization6
```

Epochs, early stopping, optimizer/scheduler and evaluation match between N4 and
N6 within each recipe. Different recipes retain different budgets; see the
[108-job protocol audit](docs/revision-runs.md#additional-108-jobs-table-5-at-n4-and-n6).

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
