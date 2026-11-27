# Revision campaign runbook

## Scope

Four datasets, N=2, N=4 and N=6, seeds 42, 1234 and 2026: 36 new runs. Only additional seeds/depth
and setup reliability are changed. No historical results or manuscript edits are included.
The effective configuration starts from each dataset's existing s3 pruning sweep variant;
variant overrides take precedence over dataset YAML, including the existing learning rate.
The root seed now reaches training instead of being silently reset to 42.

Seed identity: the historical base YAML says 1234, but the pre-fix direct-training code
used `training.seed` with fallback 42; no variant supplied that override. This establishes
code behavior, not the seed provenance of each saved historical checkpoint, which lacks
an immutable run manifest. The configured training seeds are 42, 1234 and 2026.
Each depth has three revision runs per dataset; historical runs are not counted toward
these three, even if they might have used the same numerical seed. N=6 uses pruning after blocks 1 through 6 with
the same dataset-specific keep ratios and training settings as the other depths.

## Commands

```bash
bash run.sh --revision --dry-run
bash setup.sh bgl --smoke
bash run.sh --revision --dataset bgl --smoke
bash setup.sh bgl
bash run.sh --revision --dataset bgl
```

Repeat the last two commands for `spirit`, `thunderbird`, then `hdfs`. Omit `--dataset`
only when intending to run the whole 36-run matrix. Use `--list --dataset bgl` to inspect
registry status; revision output folders also contain effective configuration and logs.
`--force` overwrites the selected run's artifacts. Do not use it for routine continuation.

## Storage on a 40 GB server

Setup uses `uv sync --locked --no-cache` to avoid retaining a second package-download cache.
Python 3.12 is selected by `.python-version`. The pip fallback is not lockfile-reproducible;
use uv for the revision campaign. The raw Loghub archives are not required.

The shared parsed archive is 0.625 GiB. Only requested source CSVs are extracted; all four
structured CSVs together are approximately 8 GB before processed copies. Full setup may
retain source CSVs, processed CSVs and session intermediates simultaneously. FastText is
about 1 GB on disk and requires additional RAM when loaded. Runtime package size depends
on platform. Do not equate disk capacity with sufficient RAM for full pandas preprocessing.

Run one dataset at a time. Before the next dataset, check `df -h .` and
`du -sh .venv data results`. Scripts do not automatically delete earlier datasets.
After all nine runs for a dataset complete and results are backed up, its extracted source
folder under `data/logadempirical/{BGL,Spirit,Thunderbird,HDFS}` and its intermediate
`*.csv` / `sessions.pkl` under `data/processed/<dataset>` can be removed if space is needed.
Keep the shared ZIP, FastText cache, train/test pickles, template JSON, event_vectors.npy,
and all results. Never remove unrelated data or the results registry. Re-extraction from
the verified ZIP is available if source CSVs are needed again.

## Evidence and interpretation

Each run includes `manifest.json`, `effective_config.yaml`, `training_log.json`,
`best_model.pth`, `scores.npz`, detection metrics/charts and `run.log`. Manifest hashes
identify the processed train/test data and embeddings actually used. Source hashing
includes Python scripts, YAML configs and uv.lock, so uncommitted source changes remain
visible independently of Git HEAD. GPU timing/memory are operational diagnostics, not
energy measurements.

Smoke is 200,000 source rows, 2 epochs × at most 2 training batches and at most 16 test
samples, with real FastText embeddings. It has separate data and result IDs and cannot
mark full runs completed. It verifies execution and finite gradients only, not convergence,
statistical sufficiency or full-dataset memory consumption. An empty class fails explicitly.

The legacy protocol still chooses thresholds using test labels and checkpoints using
training loss. No validation holdout was introduced. Treat results accordingly; do not
present smoke F1 or the historical run as a newly verified independent seed.

## Local verification of the earlier 2026/2027 matrix

Verified locally on 2026-11-27 with Python 3.12.10, PyTorch 2.3.1+cu121 and an
NVIDIA GeForce RTX 4060 Laptop GPU:

- PASS: locked environment install, actual setup with checksum-verified LogADEmpirical ZIP
  and real FastText download. An interrupted ZIP download was recovered on retry.
- PASS: required archive members/CSV headers for all four datasets; only BGL and HDFS
  were extracted locally. No raw Loghub archives were downloaded.
- PASS: BGL and HDFS first-200k-line preprocessing and embedding generation, covering
  chronological windows and block-ID grouping with separate HDFS labels.
- PASS: eight GPU smoke runs (two datasets × two depths × two seeds), two epochs and
  two optimizer steps per epoch: 32 optimizer steps total. All block gradient norms and
  128 prediction scores were finite; no loss/gradient NaN or Inf batches occurred.
- PASS: checkpoint reload through prediction, separate initial parameter hashes for the
  two seeds, complete effective-config/manifests, and smoke/full result isolation.
- PASS: repeated BGL setup reused its data/embedding cache; repeated runner skipped all
  four completed smoke IDs. No full revision ID was marked completed.
- PASS: 10 regression tests, shell/Python syntax, targeted Ruff checks (E9/F63/F7/F82),
  wheel build including new data modules, diff whitespace check and source review.
- PASS: SHA-256 checks against the earlier audit confirmed 364 historical result files
  were unchanged (registries received the new smoke entries).

Runtime artifacts are git-ignored under `results/{bgl,hdfs}/smoke_rev_*/`; the local
machine-readable verification is `results/revision-smoke-verification.json`. These outputs
and downloaded datasets are not part of the commit. Local `.venv` measured about 4.9 GiB;
source/cache/smoke data for BGL+HDFS about 5.6 GiB. These are observed partial-setup sizes,
not a measured peak for full processing of all four datasets.

NOT RUN: full 24-run campaign, full-size preprocessing, Spirit/Thunderbird training,
energy measurements, server execution or remote push. Smoke does not establish N4/N6
convergence or long-run gradient stability.

### N=6 extension verification

After extending the matrix to 24 runs, all 10 regression tests and the dry-run matrix
check passed. Four additional real-data N=6 GPU smoke runs (BGL/HDFS ×2026/2027)
completed, each with two epochs ×two batches. Gradient norms for all six blocks and
64 prediction scores were finite; no loss/gradient NaN or Inf batches occurred. Prediction
loaded each saved checkpoint. The two seeds produced distinct initial parameter hashes.
The runner skipped all eight previously completed N2/N4 smoke runs; SHA-256 checks
confirmed their 72 artifact files were unchanged. Targeted lint, shell syntax and diff
checks passed. Evidence: `results/depth6-smoke-verification.json` and per-run artifacts.
Full 24-run training and remote push remain NOT RUN.

### Three-seed matrix update

The current matrix replaces seeds 2026/2027 with 42/1234/2026: 36 runs total,
nine per dataset. Seed 2026 keeps its existing run IDs; seed 2027 is no longer
scheduled. Completed matching revision IDs are skipped; historical variant IDs
are separate. The smoke evidence above covers the earlier seed set and is not
training evidence for seeds 42/1234. Full training of the new matrix is NOT RUN.

Verification: all 10 regression tests, targeted Ruff checks (E9/F63/F7/F82),
36-run CLI matrix test, nine-run BGL wrapper dry-run, diff checks and source review
PASS. Initialization is repeatable for each configured seed and distinct across
the three seeds. These checks do not constitute new full training or GPU smoke runs.
