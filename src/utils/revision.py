"""Original 136 batch-64 jobs followed by 20 matched N2 pruning controls."""

from copy import deepcopy

KEEP_RATIOS = {"bgl": 0.60, "spirit": 0.50, "thunderbird": 0.90, "hdfs": 0.50}
# Selected N2 ratios; preserve the original sweep order above.
CONTROL_RATIOS = {"bgl": 0.60, "hdfs": 0.50, "spirit": 0.50, "thunderbird": 0.50}
SEEDS = (42, 1234, 2026)
ADDITIONAL_SEEDS = (1234, 2026)
DEPTHS = (2, 4, 6)
REVISION_BATCH_SIZE = 64
SWEEP_RATIOS = (0.50, 0.60, 0.70, 0.90)
SMOKE_LINES = 200_000


def revision_runs(dataset):
    # N2: reuse historical seed42; add two seeds for four ratios and LayerNorm.
    preferred = KEEP_RATIOS[dataset]
    ratios = (preferred, *(ratio for ratio in SWEEP_RATIOS if ratio != preferred))
    sources = [f"s3_kr{round(ratio * 100):03d}" for ratio in ratios]
    runs = [(source, 2, seed) for source in [*sources, "s1_spikelog_sdsa"]
            for seed in ADDITIONAL_SEEDS]
    # N4/N6: sweep every ratio with all three seeds at each depth.
    runs.extend((source, depth, seed) for depth in (4, 6)
                for source in sources for seed in SEEDS)
    return runs


def control_runs(dataset):
    source = f"s3_kr{round(CONTROL_RATIOS[dataset] * 100):03d}"
    return ([("s2_spikelog_bspn", 2, seed, "none") for seed in ADDITIONAL_SEEDS]
            + [(source, 2, seed, "random") for seed in SEEDS])


def revision_plan(datasets):
    """Finish all original jobs before controls, including after interruption."""
    datasets = tuple(datasets)
    return ([(ds, source, depth, seed, None) for ds in datasets
             for source, depth, seed in revision_runs(ds)]
            + [(ds, *run) for ds in datasets for run in control_runs(ds)])


def configure_revision(config, depth, seed, smoke=False, *, strategy=None):
    config = deepcopy(config)
    config["seed"] = seed
    config["training"]["seed"] = seed
    config["training"]["gradient_telemetry"] = True
    config["training"]["batch_size"] = REVISION_BATCH_SIZE
    model = config["model"]
    model["layers"] = depth
    if strategy is not None:
        if depth != 2 or model["norm"] != "bspn" or strategy not in ("none", "random"):
            raise ValueError("Controls require N2 BSPN with none/random selection")
        expected = "spikelog_sdsa_pruned" if strategy == "random" else "spikelog_sdsa"
        if model["architecture"] != expected:
            raise ValueError("Control source architecture does not match strategy")
    if model["architecture"] == "spikelog_sdsa_pruned":
        ratio = model["keep_ratio"]
        model["prune_after_layers"] = list(range(1, depth + 1))
        run_id = f"rev_n{depth}_seed{seed}_kr{round(ratio * 100):03d}"
        if strategy == "random":
            model.update(pruning_strategy="random", pruning_seed=seed)
            run_id = f"rev_random_n{depth}_seed{seed}_kr{round(ratio * 100):03d}"
    elif model["architecture"] == "spikelog_sdsa" and model["norm"] == "layernorm":
        model["prune_after_layers"] = []
        model.pop("keep_ratio", None)
        run_id = f"rev_ln_n{depth}_seed{seed}"
    elif strategy == "none":
        model["prune_after_layers"] = []
        model.pop("keep_ratio", None)
        run_id = f"rev_bspn_n{depth}_seed{seed}_noprune"
    else:
        raise ValueError("Revision supports only the BSPN pruning sweep and unpruned LayerNorm")
    run_id += f"_bs{REVISION_BATCH_SIZE}"
    config["variant"].update(id=run_id, name=run_id)
    config["experiment"] = {"kind": "revision", "threshold_protocol": "legacy_test_optimized"}
    if strategy is not None:
        config["experiment"]["control_strategy"] = strategy
    if smoke:
        configure_smoke_data(config)
        config["variant"]["id"] = "smoke_" + run_id
        config["experiment"]["kind"] = "smoke"
        config["training"].update(max_epoch=2, max_batches=2, batch_size=8, num_workers=0)
        config["detection"]["max_samples"] = 16
        config["data"]["n_comparisons"] = 2
    return config


def configure_smoke_data(config):
    # Thunderbird first anomaly is after line439k; 200k leaves an empty train pool.
    lines = 1_000_000 if config["dataset"]["name"] == "thunderbird" else SMOKE_LINES
    config["data"]["output_dir"] = f"data/smoke/{lines}"
    config["data"]["raw_dir"] = "data/smoke/raw"
    config["dataset"]["sample_lines"] = lines
