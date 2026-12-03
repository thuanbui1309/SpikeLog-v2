"""Prepare selected parsed datasets without downloading raw Loghub archives."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.prepare import ensure_data
from src.data.embedding import generate_event_vectors
from src.utils.common import load_config
from src.utils.revision import KEEP_RATIOS, configure_smoke_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", type=str.lower)
    parser.add_argument("--smoke", action="store_true", help="Prepare separate smoke data: first200k lines, Thunderbird1M")
    args = parser.parse_args()
    datasets = args.datasets or list(KEEP_RATIOS)
    if set(datasets) - KEEP_RATIOS.keys():
        parser.error(f"Choose from {', '.join(KEEP_RATIOS)}")
    for dataset in datasets:
        config = load_config(str(ROOT / "configs/base.yaml"),
                             str(ROOT / "configs/variants/s3_kr060.yaml"),
                             str(ROOT / f"configs/datasets/{dataset}.yaml"))
        if args.smoke:
            configure_smoke_data(config)
        ensure_data(config, str(ROOT), dataset)
        generate_event_vectors(config, str(ROOT))


if __name__ == "__main__":
    main()
