# Revision campaign: 156 new runs + 24 historical results

## Approved scope

Four datasets, batch 64, training seeds 42/1234/2026. Each dataset has 39 new runs:

| Research purpose | Configuration | Reused seed 42 | New runs |
|------------------|---------------|---------------|----------|
| RQ1/RQ6 | N2 BSPN, ratios 0.50/0.60/0.70/0.90; add 1234/2026 | 16 | 32 |
| RQ2 | N2 LayerNorm without pruning; add 1234/2026 | 4 | 8 |
| Depth comment | N4/N6 BSPN, all four ratios, all three seeds | 0 | 96 |
| RQ6 reference | N2 BSPN without pruning; add 1234/2026 | 4 | 8 |
| Pruning control | N2 BSPN random pruning; matched ratio, all three seeds | 0 | 12 |
| Total across four datasets | | 24 | 156 |

Every depth sweeps ratios 0.50/0.60/0.70/0.90. Historical preferred ratios only
determine execution order. Compare ratios using the three-seed mean at each dataset
and depth, retaining all seed results. Pruning is applied after every block. RQ1 headline results are a subset of RQ6; they add no training runs.
RQ3 and energy experiments remain unchanged/deferred. There is
no deeper LayerNorm control in this original campaign, so these runs alone do not establish causal superiority of
BSPN gradient stability over LayerNorm at depth 4/6.

The original 136 jobs retain their IDs, configurations and execution order. The 20
controls are appended **after all four datasets' original jobs**, including on restart.
With `--dataset`, the selected dataset's 34 original jobs precede its five controls.

| Dataset | Depth | Random keep ratio | No-pruning seeds | Random seeds |
|---------|-------|-------------------|------------------|--------------|
| BGL | 2 | 0.60 | 1234, 2026 | 42, 1234, 2026 |
| HDFS | 2 | 0.50 | 1234, 2026 | 42, 1234, 2026 |
| Spirit | 2 | 0.50 | 1234, 2026 | 42, 1234, 2026 |
| Thunderbird | 2 | 0.50 | 1234, 2026 | 42, 1234, 2026 |

These ratios were selected by observed three-seed mean F1 at N2; this is not a
validation-set selection claim. Keep ratios are fixed in the control plan. Thunderbird's
historical sweep order remains 0.90 first; its new random control uses 0.50.

Random controls inherit the corresponding s3 L1 recipe: architecture, initialization
seed, data, pruning locations, optimizer, schedule, clipping and detection protocol.
Only token selection changes. Random pruning operates in both training and inference,
with K=max(1,floor(T*ratio)) dense positions retained. Nonzero positions are sampled
uniformly before filling any zero slots, matching L1's active-token budget on the same
input rather than wasting random selections on padding. Mask RNG is independent of
model/data/reference RNG, uses separate train/eval streams and is saved in checkpoints.

No-pruning controls inherit the original s2 BSPN recipe and extend its historical seed42
reference. They are not a pure pruning-only ablation against s3: s2 retains max_epoch50 /
clip5, while s3 retains max_epoch80 / clip1. LayerNorm retains its original s1 recipe.
Variant settings still override dataset settings; dataset patience and other hyperparameters
remain unchanged. Interpret the reference comparison at the method-configuration level.

## Continue on the server

```bash
git pull --ff-only origin main
bash run.sh --revision --dry-run
bash run.sh --revision
```

The preview prints exactly 156 full-run lines. `--dataset bgl` restricts both preview and
execution to 39 runs; the same applies to the other three datasets. Execution is sequential.
Use a persistent terminal session such as tmux when disconnecting SSH.

If setup previously completed and `data/` and `.venv/` remain intact, setup is unnecessary.
For missing data, run `bash setup.sh <dataset>` before that dataset's revision command.
The wrappers use uv and the locked environment; the pip fallback does not provide the
same lockfile guarantee.

**Keep existing `results/`.** Stop the current runner before pulling and restart one
runner with the same command. Completed original jobs skip; an incomplete job resumes
from its last committed epoch. The controls run after the remaining original jobs.
No setup rerun is needed when processed data and event vectors are intact.

The 24 retained historical metrics and artifact hashes are tracked outside results in
`reproduction/historical-seed42.json`. The snapshot contains metrics, not all historical
weights or logs. Full original artifacts remain in the research backup. This expansion
adds four s2 BSPN no-pruning records; it does not change the original 20 records.

Historical seed 42 is inferred from the pre-fix code's `training.seed` fallback 42; the
original root YAML 1234 did not set this field. Original checkpoints do not embed a seed
manifest. Preserve this provenance limitation; reused historical metrics are not newly
trained or bitwise-reproduced runs. Report all three seeds with mean and sample standard
deviation, identifying the historical contribution.

## IDs, skipping and interruption

New pruned IDs: `rev_n<depth>_seed<seed>_kr<ratio>_bs64`.
New LayerNorm IDs: `rev_ln_n2_seed<seed>_bs64`.
New no-pruning BSPN IDs: `rev_bspn_n2_seed<seed>_noprune_bs64`.
New random IDs: `rev_random_n2_seed<seed>_kr<ratio>_bs64`.
Old unsuffixed and `_bs128` outputs do not count as these 156 jobs. Historical N2/seed42
L1, LayerNorm and no-pruning BSPN are reused; random pruning trains all three seeds.
This is matrix design, not a hardcoded completed-run count.

Rerun the same command after an interruption:

```bash
bash run.sh --revision
```

- Completed registry ID: skip training and prediction.
- Incomplete run with `last_training_state.pt`: restore model, optimizer, scheduler,
  RNG (including random masks), best weights and history from the last committed epoch.
- Interrupted mid-epoch: repeat that epoch; retain earlier completed epochs.
- Training complete but prediction incomplete: continue to prediction.
- Partial weights without full training state: restart that run from epoch 1 explicitly.
- Incompatible config/data or corrupt training state: fail instead of silently resuming.

Keep registry, checkpoint, manifests, effective config and data when continuing.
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
`bash setup.sh bgl --smoke`. It uses separate first200k-line data (Thunderbird first1M to include training anomalies),
two epochs × two batches,
batch 8, two references and up to 16 test samples. It tests execution, not convergence or
full-data capacity. Full training remains server work.

The regression suite checks all 156 unique jobs, exact preservation of the original 136
configurations, global append order, 24 historical records, control recipe matching,
completion skips, random token budgets/gradients, independent RNG streams and checkpoint
restoration. An interrupted random-backbone training run is compared with continuous
training with both zero and two DataLoader workers. Smoke outputs have separate IDs and
must not be reported as research measurements.

Verified locally for this expansion: 30 regression tests PASS; shell preview156 jobs;
all20 added configurations completed GPU train/predict smoke (two epochs × two batches),
with finite loss, per-block gradients, metrics and scores. All20 completed jobs skip on
rerun, and prediction retries for all12 random models reproduce identical scores/metrics.
These checks establish bounded execution and resume behavior, not full-data convergence.

The [historical reproduction probe](../reproduction/README.md) is optional diagnosis,
not a gate before retraining. Original BGL checkpoint inference was locally verified to
match saved historical metrics and all 9,427 predictions on server-identical input files.
Training from scratch did not reproduce the historical trajectory. The approved campaign
reuses the original seed 42 results rather than retraining them to force numerical agreement.

## Spirit fixed-random inference diagnostic

Run from the repository root after the three Spirit random-pruning runs finish:

```bash
.venv/bin/python spikelog-fixed-random.py \
  --output "diagnostics/random_fixed_$(date +%Y%m%d_%H%M%S)"
```

This performs six predictions: original dynamic random pruning and sequence-fixed
random priorities for each of seeds 42, 1234 and 2026, at N=2 and KR=0.50.
It reuses the existing random-trained checkpoints without retraining. Token budget,
reference sampling and the legacy test-label threshold optimization are unchanged.
This is an exploratory inference sensitivity diagnostic, not an independently
trained alternative baseline. Identical embedded sequences share priorities;
the retained count still depends on padded length under the existing semantics.

The output directory must be new. Metrics are printed and saved in `report.json`,
with separate scores and logs for every prediction. Original artifacts are preserved.
The script stops if dynamic prediction fails to reproduce archived scores exactly
or if actual input/reference traces differ between strategies. Add `--repeat-fixed`
to verify exact fixed-mode replay (nine predictions total). `--smoke` uses existing
smoke artifacts only; its metrics are not research results.

## Context-aware L1 Spirit pilot

Approved scope: three new full training runs, Spirit only, N=2, KR=0.50,
seeds 42/1234/2026, batch64. This pilot is separate from the 156-job revision.

```bash
bash run.sh --spirit-pruning-pilot --dry-run
bash run.sh --spirit-pruning-pilot --smoke
bash run.sh --spirit-pruning-pilot
```

The full command writes `results/spirit/pilot_context_l1_n2_seed<seed>_kr050_bs64/`.
Rerunning it skips completed jobs and resumes interrupted jobs from the last saved
epoch. Smoke outputs have a separate `smoke_` prefix and use 2 epochs x 2 batches.
There is no force option in this pilot launcher; existing results are preserved.

Only selection changes: for the post-block tensor x, count M nonzero token vectors
and rank by `||M*x_i - sum_j(x_j)||_1`, excluding zero positions from priority.
This equals M times mean-centered L1 in exact arithmetic. K still uses padded
length, exactly as in the existing L1/random recipes; if M<K, only M nonzero tokens
can survive. No persistent token mask or architectural change is introduced.
Pruning remains after each complete SDSA block, during training and inference.
No extra trainable parameters or RNG draws are introduced. Scoring costs O(BTD)
plus existing Top-K and adds accumulation, multiplication and subtraction. Float
scoring is not proof of integer deployment or energy savings.

The recipe inherits the existing `s3_kr050` revision configuration: 80 epochs maximum,
patience20, Adam/LR schedule/gradient clipping, checkpoint selection, references,
data and legacy test-label threshold optimization remain unchanged. All three
seeds are reported; this is exploratory because Spirit test results are already
known. Assess recall and F1 recovery for seeds1234/2026, regression at seed42, and
mean F1 against both original random and unpruned BSPN. No recovery is guaranteed.
Only a successful pilot justifies a separately approved broader experiment.

Local verification: three Spirit smoke runs passed (2 epochs x 2 batches, 16 test
samples each), with finite loss/gradients/scores. Completed-run skipping and
interrupted-training resume were tested. Existing 141 Spirit artifact hashes were
unchanged, and the original revision matrix still contains 156 jobs. These smoke
metrics are technical checks only. Full pilot training has not been run locally.


## N4 controls: original S1/S2 recipes, corrected 2026-12-05

The approved meaning is S1 + two SDSA blocks and S2 + two SDSA blocks.
S1 loads `s1_spikelog_sdsa.yaml` directly; S2 loads `s2_spikelog_bspn.yaml`
directly, with base/dataset/variant merge order unchanged. Only model.layers
changes to 4. Seed/batch64 and gradient telemetry are set for the campaign;
normalization, bias, all other model fields and the source training recipe stay
unchanged. These controls are not derived from S3 by switching off pruning.

| Group | Source | Max epochs | Patience | Clip | LR |
|---|---|---:|---|---:|---|
| S1 N4 | s1_spikelog_sdsa | 50 | 15; HDFS20 | 5 | 5e-4 |
| S2 N4 | s2_spikelog_bspn | 50 | 15; HDFS20 | 5 | 5e-4; HDFS1e-4 |
| Random N4 | selected s3_kr | 80 | 20 | 1 | 5e-4 |

Order: Spirit, BGL, Thunderbird, HDFS. Each dataset has S2 (three seeds), random
(three seeds), S1 (three seeds); seeds 42/1234/2026, batch64, total 36 active IDs.
Random KR: Spirit/BGL/Thunderbird 0.70, HDFS 0.60. Existing L1 N4 sweep is reused.
New source-specific IDs are `ctrl_n4_s2_seed<seed>_bs64` and
`ctrl_n4_s1_seed<seed>_bs64`. Random IDs/configuration/metadata are unchanged:
`ctrl_n4_random_kr<ratio>_seed<seed>_bs64`, preserving skip and resume.

Stop the old queue before pulling. Then:

```bash
git pull --ff-only origin main
bash run.sh --depth4-controls --dry-run
bash run.sh --depth4-controls --workers 2
```

The first real launch automatically archives ONLY the old
`ctrl_n4_bspn_noprune_seed<seed>_bs64` and `ctrl_n4_ln_noprune_seed<seed>_bs64`
folders/registry entries across all four datasets under
`results/_archive/n4-s3-recipe-v1/<dataset>/`. It preserves all files and copies
the old registry metadata before removing the active entries. No checkpoint or
result is deleted. Already moved entries are handled on retry; conflicts or active
old workers stop migration before any moves. The dry-run never archives. Smoke
mode archives only the equivalent smoke IDs. Reports exclude the exact obsolete
IDs even before migration and never aggregate archived results. They name the
new groups S1/S2 original recipe. Unrelated results, the 156 revision jobs, pilots,
and historical snapshots are untouched. New S1/S2 jobs start fresh and cannot
resume old S3-recipe checkpoints; their own interrupted runs resume normally.

The replaced controls used the wrong recipe for the requested S1/S2 depth
extensions. They remain archived for provenance, not substituted into the corrected
results. There are 24 replacement jobs, not a retraining of the 12 random jobs.
The corrected S1/S2 versus S3 comparison includes different training recipes;
do not describe it as a pruning-only ablation. S1 versus S2 also differs in bias
and, on HDFS, LR. Legacy test-label threshold selection is unchanged.

Verification PASS (2026-12-05): 40 targeted tests cover source-recipe equality,
archive safety/idempotence, report/monitor isolation and resume. The actual N4
S1/S2 backbones resumed identically to uninterrupted fixture training with zero
and two DataLoader workers. All 12 random full configs and 12 smoke configs are
identical to the pre-correction commit, including metadata.

An isolated GPU campaign with two workers archived 24 old smoke runs, skipped
12 existing random runs and completed all 24 corrected S1/S2 smokes (two epochs,
two batches per epoch). Losses, gradients and scores were finite. SHA256 checks
verified 360 old/random files unchanged; archived registry entries were preserved.
Reports exclude obsolete IDs, monitor shows 36/36 complete, and a second launch
skips all 36. Smoke metrics are not research results. Evidence is in
`results/n4-recipe-correction-verification.json`; temporary artifacts/logs are in
`/tmp/spikelog-n4-corrected-smoke` and `/tmp/n4-corrected-smoke.log`.
Lint, diff checks and independent source review passed. No full server training
or server migration was executed locally; server migration occurs on launch.


## Hybrid Context-Random Spirit pilot

Approved follow-up: exactly three new runs, Spirit N=2, KR=0.50, batch64,
seeds42/1234/2026. The context allocation is fixed at floor(K/2), with the
remaining K-floor(K/2) positions sampled uniformly without replacement from
unselected active tokens, filling zero slots only if necessary under legacy K.
The score is the same `||M*x_i-sum_j(x_j)||_1` as the context-L1 pilot. Exactly K
unique positions are selected; only min(K,M) can be nonzero. No persistent mask,
additional parameters or tunable allocation is introduced. Two Top-K operations
and contextual reductions add scoring overhead; no energy improvement is claimed.

```bash
bash run.sh --spirit-hybrid-pilot --dry-run
bash run.sh --spirit-hybrid-pilot --smoke
bash run.sh --spirit-hybrid-pilot
```

Full results use `pilot_hybrid_context_random_n2_seed<seed>_kr050_bs64` under
`results/spirit/`. Smoke IDs are separately prefixed. Completed jobs skip and
interrupted jobs resume; the launcher exposes no force option. Neither the
36 N4 controls nor the earlier three context runs are launched by this command.

Random selection is active in training and inference, with the existing random
baseline's independent CPU generators: training seed s, evaluation seed s+1,
and RNG states saved with the checkpoint. Global data/reference RNG is untouched.
Every other training/data/evaluation setting is inherited unchanged from the
context pilot (maximum80 epochs, patience20, clip1, legacy test-label threshold
optimization). This is exploratory, not a confirmatory test or evidence of BSPN
quantization-error compensation. Report all seeds, recall/F1 changes, precision
trade-offs and comparison with original random/no-pruning; do not expand the
search or tune the allocation without approval.

Local verification: 35 unit/regression tests PASS, including continuous versus
interrupted/resumed hybrid backbone training. All3 Spirit smoke runs passed
(2 epochs x 2 batches, 16 test samples), with finite loss/gradients/metrics. All261
pre-existing Spirit non-registry artifacts retained their hashes. Completed-run
skipping was checked. No full pilot training was run locally; smoke metrics are
not research evidence. Record: `results/hybrid-pilot-smoke-verification.json`.

## Parallel N4 queue and terminal result report

Current scope: use the corrected 36 N4 configurations above; run at most two
independent processes by default. `--workers N`
changes concurrency only (use 1 for sequential execution). A worker finishing
one job takes the next incomplete job of the same dataset. The scheduler drains
and verifies all nine completed registry entries before proceeding from Spirit
to BGL, Thunderbird, then HDFS. It prepares shared data/embeddings once before
starting workers. Existing random and corrected S1/S2 checkpoints/completed IDs are reused.
Superseded S3-derived unpruned controls are archived, never reused.

```bash
bash run.sh --depth4-controls --workers 2
# Report every available full result, historical snapshot, and pending N4 controls:
bash run.sh --report-results
# Save exactly the same report while printing it:
bash run.sh --report-results | tee "results-report-$(date +%Y%m%d_%H%M%S).txt"
# Compact scope: all N4 controls plus existing N4 L1 ratios:
bash run.sh --report-results --scope n4
bash run.sh --report-results --scope n4 --dataset spirit
```

Stop the old sequential runner before starting the new scheduler: a process
already running old code cannot participate in the new locks. Do not delete
results or use force. Ctrl+C/SIGTERM stops scheduler-owned worker process groups;
resume repeats only work after the last committed epoch. Per-run ownership locks
prevent duplicate writers; registry updates lock the complete read/modify/write
transaction. One scheduler owns this campaign at a time. If a worker fails, no
further jobs are dispatched, other active jobs are allowed to complete, and the
campaign stops before the next dataset. Inspect that run's `launcher.log`, fix
the cause, then rerun the same command. Locks release on exit, even after a crash;
never delete a lock file while its process is active.

Each run keeps `run.log`; `launcher.log` also captures worker startup/errors.
The parent terminal prints start/exit/skip, dataset completion events and a
per-worker progress snapshot every five seconds (epoch/batch, loss, best loss,
LR, rate/ETA as available in logs). Worker
count is a fixed upper bound, not a VRAM/RAM availability guarantee; no automatic
resource admission or speedup claim is made. Lower `--workers` after an OOM.
Per-process RNG is unchanged. Random identities are preserved; corrected S1/S2
use separate IDs as specified above.
Concurrent timings are contended, not isolated training-overhead measurements.

Reporting is read-only and does not load checkpoints, launch inference, or use
CUDA. It shows metric source, status, configuration from manifests when available,
P/R/specificity/F1, counts, threshold, last/best logged epoch, epoch-time sum,
peak allocated CUDA memory and last-invocation profiler times. Missing/corrupt
metrics are explicit NA/warnings. It computes N4 group means/sample SD only for
three available seeds, without mixing smoke results or historical snapshots.
Historical seed42 snapshots are printed separately (not counted as extra runs).
ACTIVE requires a held run lock; legacy `running` entries without locks are
ambiguous between interrupted and an old still-running process. Logs may be one
epoch ahead of committed checkpoints; cumulative epoch times exclude discarded
partial/replayed work. `--smoke` reports technical artifacts separately.

Historical launcher verification, before the S1/S2 recipe correction above:
27 targeted unit/regression tests passed, covering
concurrent registry updates, exclusive run locks, dataset barrier, failure dispatch,
interruption cleanup, exact resume and read-only reporting. All36 two-epoch GPU
smoke jobs passed in an isolated temporary checkout with three workers. Metrics,
losses and gradients were finite; all36 score arrays exactly matched the previous
sequential smoke artifacts. Rerunning skipped all36. All1,490 pre-existing result
files checked retained their hashes. Lint/syntax/diff checks and independent source
review passed. Evidence: `results/parallel-n4-smoke-verification.json`; temporary
logs/report are under `/tmp/spikelog-parallel-*`. That historical check did not validate the corrected source recipes; see the
new verification above. Full server training and deployment were not part of
that local smoke.


## Live worker monitor

The first parallel launcher redirected worker output to files but did not display
ongoing epoch/batch progress in the parent terminal. The monitoring fix restores
five-second per-worker progress snapshots there, without changing training or
checkpoint configuration. Newly launched parent queues use this automatically.

To monitor an already-running queue, open a second terminal/tmux window; do not
interrupt training. After pulling the monitoring update, run:

```bash
bash run.sh --monitor-runs
# Optional controls:
bash run.sh --monitor-runs --dataset spirit --interval 3
bash run.sh --monitor-runs --once  # one snapshot suitable for copying
bash run.sh --monitor-runs --no-clear  # explicitly append snapshots to terminal history
```

This separate CLI reads existing run locks, registry, bounded log tails and
training history. It works with workers started before this monitoring update;
no restart is needed. Ctrl+C in the monitor stops only the monitor. Ctrl+C in the
training queue terminal still stops training workers. The display follows newly
started runs and datasets automatically, shows all active N4 runs, per-dataset
completed counts, current phase, epoch/batch progress, batch-average loss, last
logged epoch loss/best/LR, throughput/ETA reported by tqdm, and log freshness.
Batch/scoring ETA is not a full-run/campaign completion estimate. A stale log is
not proof of a stalled process. Last logged epoch is not guaranteed to be committed
in the resume checkpoint yet. Invalid/in-progress history JSON is tolerated and
retried on the next refresh. Smoke is excluded unless `--smoke` is given.

The separate complete-results report remains available with `--report-results`.
No model weights, training code, RNG, configuration, evaluation or artifacts are
modified by the monitor. Lock inspection reads Linux `/proc/locks` without taking
an ownership lock, avoiding interference with a new worker acquiring its lock.
The monitor must share the workers' PID namespace and have access to `/proc/locks`.

Local verification: 33 targeted tests PASS, including real three-process live
output, log/epoch/scoring parsing, bounded current-invocation reads, no-lock
inspection, read-only snapshots, queue lifecycle and checkpoint/config regression.
The supplied real server log parsed epoch11/80, batch519/625 and its preceding
best-loss/LR correctly. Syntax/lint/diff checks and independent review PASS.
No full training rerun was needed: training/evaluation/model code is unchanged.
Publish this monitoring fix to the existing main branch for server use; existing
training can continue while the separate monitor starts in another terminal.


Live display correction: the monitor now defaults to an alternate terminal screen
and refreshes in place even when a launcher wraps stdout. It bounds each frame to
the terminal viewport so long worker names/progress lines cannot wrap and push
frames into scrollback. Ctrl+C or an exception restores the original screen and
cursor. `--no-clear` explicitly opts into appended snapshots; `--once` remains
plain, complete text for copying/export. Small windows show a truncation notice;
enlarge the pane or use `--once` to read the full snapshot. Training is unaffected;
restart only the monitor after pulling this update.
Verification of display correction: 19 monitor/queue tests PASS, including wrapped
stdout with controlling terminal 80x24. A real local 80x24 PTY refreshed repeatedly
and restored screen/cursor after Ctrl+C. Lint/diff checks and independent review
PASS. Server tmux rendering remains user runtime verification; no training rerun.
