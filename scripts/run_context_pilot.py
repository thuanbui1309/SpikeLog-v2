"""Run only the approved Spirit context-L1 pilot (three seeds, N2, KR0.50)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_variant import DATASETS_DIR, run_variant
from src.utils.context_pilot import PILOT_SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Isolated 2-epoch technical smoke')
    parser.add_argument('--dry-run', action='store_true', help='Print the three run IDs only')
    args = parser.parse_args()
    for seed in PILOT_SEEDS:
        run_variant('s3_kr050', 'spirit', DATASETS_DIR / 'spirit.yaml',
                    pilot_seed=seed, smoke=args.smoke, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
