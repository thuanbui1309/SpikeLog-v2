# Historical BGL reproduction probe

This is one diagnostic run before resuming the larger revision campaign. It does not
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
revision campaign until the reproduction diagnostic has been assessed.

Local bounded verification uses the cached real 200,000-line BGL subset, two epochs,
and up to eight normal plus eight anomalous test windows in an independent namespace:

```bash
# Only needed if the smoke cache is absent: bash setup.sh bgl --smoke
bash run.sh --reproduce-legacy --smoke
```

Smoke confirms source loading, training, checkpoint reload and prediction. Its metrics
are not comparable to the manuscript. Existing historical/server outputs are neither
deleted nor reused as completed reproduction runs.
