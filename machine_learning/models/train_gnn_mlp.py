"""Train GNN-MLP with the corresponding Pure GNN experiment settings."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from machine_learning.models import GNNMLP, train_pure_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("official", "verified-224"))
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    root = Path(__file__).resolve().parent / "gnn_mlp_runs" / args.dataset
    destination = root / f"run_{stamp}"
    if args.dataset == "verified-224":
        from machine_learning.models import train_verified_pure_gnn

        train_verified_pure_gnn.run(destination, kind="gnn_mlp")
    else:
        train_pure_gnn.run_training(model_cls=GNNMLP, output_dir=destination)


if __name__ == "__main__":
    main()
