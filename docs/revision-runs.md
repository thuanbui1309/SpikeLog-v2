# Revision campaign: 136 new runs + 20 historical results

## Approved scope

Four datasets, batch 64, training seeds 42/1234/2026. Each dataset has 34 new runs:

| Research purpose | Configuration | Reused seed 42 | New runs |
|------------------|---------------|---------------|----------|
| RQ1/RQ6 | N2 BSPN, ratios 0.50/0.60/0.70/0.90; add 1234/2026 | 16 | 32 |
| RQ2 | N2 LayerNorm without pruning; add 1234/2026 | 4 | 8 |
| Depth comment | N4/N6 BSPN, all four ratios, all three seeds | 0 | 96 |
| Total across four datasets | | 20 | 136 |

Every depth sweeps ratios 0.50/0.60/0.70/0.90. Historical preferred ratios only
determine execution order. Compare ratios using the three-seed mean at each dataset
and depth, retaining all seed results. Pruning is applied after every block. RQ1 headline results are a subset of RQ6; they add no training runs.
RQ3, energy/overhead and pruning-mechanism controls remain unchanged/deferred. There is
no deeper LayerNorm control, so these runs alone do not establish causal superiority of
BSPN gradient stability over LayerNorm at depth 4/6.

Each run starts from its original s3 pruning YAML or s1 LayerNorm YAML. Variant settings
still override dataset settings. BSPN max_epoch 80 / clip 1 and LayerNorm max_epoch 50 / clip 5
are retained, along with LR, optimizer and dataset patience. Batch 64 is restored.
These method configurations are not a normalization-only ablation.

## Start fresh on the server

```bash
git pull --ff-only origin main
bash run.sh --revision --dry-run
bash run.sh --revision
```

The preview prints exactly 136 full-run lines. `--dataset bgl` restricts both preview and
execution to 34 runs; the same applies to the other three datasets. Execution is sequential.
Use a persistent terminal session such as tmux when disconnecting SSH.

If setup previously completed and `data/` and `.venv/` remain intact, setup is unnecessary.
For missing data, run `bash setup.sh <dataset>` before that dataset's revision command.
The wrappers use uv and the locked environment; the pip fallback does not provide the
same lockfile guarantee.

The user-approved fresh start may remove old **server** `results/`. New results are
created automatically. Scripts do not delete results or data themselves. The 20 retained
historical metrics and artifact hashes are tracked outside results in
`reproduction/historical-seed42.json`; pulling the updated repository provides them on
an empty server output tree. This snapshot contains metrics, not all historical weights
or logs. Full original artifacts remain in the research backup. The separately bundled
BGL checkpoint is available for optional diagnostics.

Historical seed 42 is inferred from the pre-fix code's `training.seed` fallback 42; the
original root YAML 1234 did not set this field. Original checkpoints do not embed a seed
manifest. Preserve this provenance limitation; reused historical metrics are not newly
trained or bitwise-reproduced runs. Report all three seeds with mean and sample standard
deviation, identifying the historical contribution.

## IDs, skipping and interruption

New pruned IDs: `rev_n<depth>_seed<seed>_kr<ratio>_bs64`.
New LayerNorm IDs: `rev_ln_n2_seed<seed>_bs64`.
Old unsuffixed and `_bs128` outputs are separate and never count as these new 136 runs.
No N2/seed 42 training jobs are generated, even with an empty registry; they are covered
by the historical snapshot. This is matrix design, not a hardcoded completed-run count.

Rerun the same command after an interruption:

```bash
bash run.sh --revision
```

- Completed registry ID: skip training and prediction.
- Incomplete run with `last_training_state.pt`: restore model, optimizer, scheduler,
  RNG, best weights and history from the last committed epoch.
- Interrupted mid-epoch: repeat that epoch; retain earlier completed epochs.
- Training complete but prediction incomplete: continue to prediction.
- Partial weights without full training state: restart that run from epoch 1 explicitly.
- Incompatible config/data or corrupt training state: fail instead of silently resuming.

Keep registry, checkpoint, manifests, effective config and data after the fresh start.
Removing results later removes resume progress. Use `--force` only for an intentional
restart; it overwrites selected outputs. Do not use `--pending`, which also selects old
historical variants. Run only one process against a given results directory.

## Storage and evidence

The parsed source ZIP is about 0.625 GiB; all four source CSVs together are approximately 8 GB.
Preprocessing may retain CSV copies/intermediates in addition to train/test pickles.
FastText is about 1 GB on disk. Check `df -h .` and `du -sh .venv data results` on a 40 GB server.
When needed, process one dataset at a time and back up results before removing processed
CSV/session intermediates. Keep train/test pickles, template JSON, event_vectors.npy,
shared archive and FastText cache. Raw Loghub downloads are unnecessary.

New outputs include manifest/config, training_log.json, best_model.pth, full resume state,
scores.npz, detection metrics/charts and run.log. Gradient norms, nonfinite batches, epoch
time and peak CUDA memory are diagnostics; they are not energy measurements. The legacy
protocol still selects checkpoints by training loss and thresholds using test labels.

## Verification and optional diagnostics

Smoke command: `bash run.sh --revision --dataset bgl --smoke` after
`bash setup.sh bgl --smoke`. It uses separate first 200k-line data, two epochs × two batches,
batch 8, two references and up to 16 test samples. It tests execution, not convergence or
full-data capacity. Full training on the 136-run campaign remains server work.

The previous 64-job campaign is a subset of this 136-job campaign: all existing IDs
and effective configurations remain unchanged, so completed jobs skip and incomplete
jobs resume. The expansion adds 72 jobs, or 18 per dataset. The historical snapshot
continues to contribute 20 results, giving 156 total results.

Verification: 24 regression tests PASS; preview lists 136 jobs. All 64 prior effective
configurations match exactly. BGL smoke completed the 18 added jobs and skipped the
16 existing jobs; all 34 artifact sets have finite losses, gradients and scores. All
80 historical artifact hashes remain unchanged. Other datasets were checked structurally;
full campaign training remains NOT RUN locally.

The older matrix was 180 batch 128 runs. That selection is superseded. Its earlier smoke
checks are historical evidence only. Current tests verify 136 unique new jobs, absence of
N2/seed 42 retraining, exact RQ/depth coverage, 20 retained metrics, skip/resume behavior and
smoke isolation. See the project action log for prior verification history.

The [historical reproduction probe](../reproduction/README.md) is optional diagnosis,
not a gate before retraining. Original BGL checkpoint inference was locally verified to
match saved historical metrics and all 9,427 predictions on server-identical input files.
Training from scratch did not reproduce the historical trajectory. The approved campaign
reuses the original seed 42 results rather than retraining them to force numerical agreement.
