"""64 new batch-64 runs supplement 20 retained historical seed-42 results."""

from copy import deepcopy

KEEP_RATIOS = {"bgl": 0.60, "spirit": 0.50, "thunderbird": 0.90, "hdfs": 0.50}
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
    sources.append("s1_spikelog_sdsa")
    runs = [(source, 2, seed) for source in sources for seed in ADDITIONAL_SEEDS]
    # N4/N6: all three seeds, only the predeclared per-dataset pruning ratio.
    depth_source = f"s3_kr{round(preferred * 100):03d}"
    runs.extend((depth_source, depth, seed) for depth in (4, 6) for seed in SEEDS)
    return runs


def configure_revision(config, depth, seed, smoke=False):
    config = deepcopy(config)
    config["seed"] = seed
    config["training"]["seed"] = seed
    config["training"]["gradient_telemetry"] = True
    config["training"]["batch_size"] = REVISION_BATCH_SIZE
    model = config["model"]
    model["layers"] = depth
    if model["architecture"] == "spikelog_sdsa_pruned":
        ratio = model["keep_ratio"]
        model["prune_after_layers"] = list(range(1, depth + 1))
        run_id = f"rev_n{depth}_seed{seed}_kr{round(ratio * 100):03d}"
    elif model["architecture"] == "spikelog_sdsa" and model["norm"] == "layernorm":
        model["prune_after_layers"] = []
        model.pop("keep_ratio", None)
        run_id = f"rev_ln_n{depth}_seed{seed}"
    else:
        raise ValueError("Revision supports only the BSPN pruning sweep and unpruned LayerNorm")
    run_id += f"_bs{REVISION_BATCH_SIZE}"
    config["variant"].update(id=run_id, name=run_id)
    config["experiment"] = {"kind": "revision", "threshold_protocol": "legacy_test_optimized"}
    if smoke:
        configure_smoke_data(config)
        config["variant"]["id"] = "smoke_" + run_id
        config["experiment"]["kind"] = "smoke"
        config["training"].update(max_epoch=2, max_batches=2, batch_size=8, num_workers=0)
        config["detection"]["max_samples"] = 16
        config["data"]["n_comparisons"] = 2
    return config


def configure_smoke_data(config):
    config["data"]["output_dir"] = f"data/smoke/{SMOKE_LINES}"
    config["data"]["raw_dir"] = "data/smoke/raw"
    config["dataset"]["sample_lines"] = SMOKE_LINES
