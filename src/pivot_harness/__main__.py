"""Command line entry point: ``python -m pivot_harness --data <file.csv|file.h5>``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pivot_harness.metrics import OBJECTIVES
from pivot_harness.runner import HarnessConfig, run_from_config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments (defaults mirror ``HarnessConfig``)."""
    defaults = HarnessConfig(data_path=Path())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="OHLCV file (.csv or .h5)")
    parser.add_argument("--objective", choices=sorted(OBJECTIVES), default=defaults.objective)
    parser.add_argument("--trials", type=int, default=defaults.n_trials)
    parser.add_argument("--folds", type=int, default=defaults.n_folds)
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument("--pivot-left", type=int, default=defaults.pivot_left)
    parser.add_argument("--pivot-right", type=int, default=defaults.pivot_right)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--no-baseline", action="store_true", help="skip logistic regression")
    parser.add_argument("--output-dir", type=Path, default=None, help="write a JSON run record")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the harness and print the report."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = HarnessConfig(
        data_path=args.data,
        objective=args.objective,
        sequence_length=args.sequence_length,
        pivot_left=args.pivot_left,
        pivot_right=args.pivot_right,
        n_folds=args.folds,
        n_trials=args.trials,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        include_baseline=not args.no_baseline,
    )
    print(run_from_config(config, args.output_dir))


if __name__ == "__main__":
    main()
