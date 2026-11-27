"""The approved seed/depth matrix; historical variants remain unchanged."""

from copy import deepcopy

KEEP_RATIOS = {"bgl": 0.60, "spirit": 0.50, "thunderbird": 0.90, "hdfs": 0.50}
SEEDS = (42, 1234, 2026)
DEPTHS = (2, 4, 6)
SMOKE_LINES = 200_000


def revision_runs(dataset):
    ratio = KEEP_RATIOS[dataset]
    source = f"s3_kr{round(ratio * 100):03d}"
    return [(source, depth, seed) for depth in DEPTHS for seed in SEEDS]


def configure_revision(config, depth, seed, smoke=False):
    config = deepcopy(config)
    ratio = KEEP_RATIOS[config["dataset"]["name"]]
    config["seed"] = seed
    config["training"]["seed"] = seed
    config["training"]["gradient_telemetry"] = True
    config["model"].update(layers=depth, prune_after_layers=list(range(1, depth + 1)), keep_ratio=ratio)
    run_id = f"rev_n{depth}_seed{seed}_kr{round(ratio * 100):03d}"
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
