"""Run the approved 36 N4 controls, with all nine Spirit jobs first."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_variant import DATASETS_DIR, run_variant
from src.utils.depth4_controls import N4_RATIOS, depth4_control_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS), help='Run only nine jobs for this dataset')
    parser.add_argument('--smoke', action='store_true', help='Isolated 2-epoch technical smoke')
    parser.add_argument('--dry-run', action='store_true', help='Print the approved run IDs')
    args = parser.parse_args()
    for dataset, source, seed, strategy in depth4_control_plan(args.dataset):
        run_variant(source, dataset, DATASETS_DIR / f'{dataset}.yaml',
                    depth4_control=(seed, strategy), smoke=args.smoke, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
