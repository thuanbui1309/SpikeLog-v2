# Historical BGL reproduction probe

This is an optional historical diagnostic, not a prerequisite for the approved 136-run campaign. It does not
change the `--revision` matrix, select a favorable seed, or overwrite existing results.

```bash
# After pulling this change, use the already prepared full BGL data.
# If necessary: bash setup.sh bgl
bash run.sh --reproduce-legacy --dry-run
bash run.sh --reproduce-legacy
```

Run inside an existing persistent terminal session (for example tmux) if disconnecting SSH.
Keep the full train and predict phases in the same process. The command skips an already
completed attempt only when source/adapter/input identities and output hashes match.

The full probe uses the original `s3_kr060` recipe: BGL, two blocks, BSPN, keep ratio
0.60, batch 64, Adam at 0.0005, maximum 80 epochs, patience 20, two data workers and
30 references per test sample. Root seed is 1234; **effective training seed is 42**
because historical train reads `training.seed` with fallback 42 and the configs omit
that field. Prediction inherits training RNG; it is not separately seeded.

The ZIP contains exact Git bytes from candidate commit
`2e7328ccd3b43bd706f70843a7d059b7c36ad4b9` including source, three configs and the old
lockfile. Its archive/member hashes are checked before extraction. The server does
not need that historical Git object. This commit predates the recorded March 24
run; the artifact does not prove the exact deployed checkout or uncommitted changes.
The lockfile is provenance, not a replacement environment: execution uses the
current repository environment and records actual package/CUDA/GPU versions.
Historical installed versions and original processed-data hashes remain unverified.

Inputs are copied from `data/processed/bgl`; the probe does not download raw data or
regenerate embeddings. Outputs live under:

```
results/reproduction/bgl/legacy_2e7328c_full/attempt_001/
  manifest.json                 # effective config, runtime, actual input hashes
  source-manifest.json          # source candidate and exact member hashes
  module-origins.json           # confirms imports came from frozen source
  status.json                   # completion/identity/output hashes
  run.log
  results/bgl/s3_kr060/
    best_model.pth
    training_log.json
    detection_results.json
    scores.npz
    historical-comparison.json  # deltas and early losses against saved historical run
```

Historical target: precision 0.9587378641, recall 0.9669522644, F1 0.9628275442;
76 epochs, best loss at epoch 56. The saved `historical-target.json` records target
artifact hashes and the first five losses. Close F1 alone does not prove recipe/data
identity. Do not tune seeds or thresholds to force agreement. As in the historical
code, threshold search uses test labels; this probe does not turn it into validation.

## Interruptions and smoke

Historical code has no optimizer/RNG checkpoint resume. An incomplete attempt is
preserved and refused on rerun; start a new attempt from epoch 1 explicitly:

```bash
bash run.sh --reproduce-legacy --attempt 2
```

The normal revision runner retains its existing epoch resume. Do not run the full
revision campaign as part of this diagnostic command; the approved 136-run campaign is separate.

Local bounded verification uses the cached real 200,000-line BGL subset, two epochs,
and up to eight normal plus eight anomalous test windows in an independent namespace:

```bash
# Only needed if the smoke cache is absent: bash setup.sh bgl --smoke
bash run.sh --reproduce-legacy --smoke
```

Smoke confirms source loading, training, checkpoint reload and prediction. Its metrics
are not comparable to the manuscript. Existing historical/server outputs are neither
deleted nor reused as completed reproduction runs.

## Paired checkpoint diagnostic (no detector training)

The historical checkpoint is included as `reproduction/historical-bgl-kr060.pth`
with SHA256 `4f530c286657e0d9e3355f99e85f7a0bbc1038734bbff7fc33c9228986473bde`,
matching the locally retained March artifact recorded in `historical-target.json`.
This lets a new server evaluate the original weights without a historical Git object
or the old server disk.

```bash
uv run --locked python scripts/compare_checkpoints.py \
  --checkpoint historical=reproduction/historical-bgl-kr060.pth \
  --checkpoint restored=results/reproduction/bgl/legacy_2e7328c_full/attempt_001/results/bgl/s3_kr060/best_model.pth \
  --output results/reproduction/paired-server-001
```

Use a new output directory for another diagnostic; existing outputs are refused.
Each checkpoint is evaluated on identical per-test-item reference indices, generated
once with reference seed1234 and saved in `reference-bank.npz`. This reference seed
is unrelated to the training seed; it is fixed before inspecting diagnostic scores.
The model, scoring and threshold search come from the verified historical archive.
Inputs, checkpoint hashes, configuration and runtime are recorded in `manifest.json`;
`metrics.json` contains the comparison, with per-checkpoint scores saved separately.

This is a controlled inference diagnostic, not exact replay of historical RNG.
Thresholds remain optimized separately on test labels under the legacy protocol.
Do not interpret closeness of F1 alone as proof of training or data provenance.
The reference bank is independent of model initialization and DataLoader worker RNG.
Batch 64 is retained: BGL includes a final partial window of99 events. Changing
batch composition for variable-length inputs can additionally change padding behavior
and is not covered by this diagnostic.

### Verified local diagnostic, 2026-11-27

All six processed input files match the supplied server SHA256 hashes, including
FastText embeddings. The original March checkpoint on all 9,427 current test samples
yields exactly the saved precision0.9587378641, recall0.9669522644 and F10.9628275442;
TP790/TN8576/FP34/FN27. All9,427 predicted labels match historical predictions.
Scores are not bitwise equal under the different reference bank (correlation0.9995555);
the selected threshold is2.5904281 versus historical2.5927641.

This reproduces inference from the original checkpoint, not training from scratch.
Two isolated one-epoch frozen-source runs on RTX4060Laptop with seed 42/batch 64
produce identical model tensors and loss1.1248362513, versus historical1.0840303705
and server-restored1.1191315407. Early running losses initially match the historical
log, then diverge. The input-cache mismatch hypothesis is weakened by the successful
checkpoint evaluation; original runtime/source provenance is still incomplete.
No detector hyperparameter, seed or threshold procedure was tuned to obtain these
results. See `local-diagnostic-summary.json` for hashes, metrics and runtime.
