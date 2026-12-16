"""Command line access: ``python -m pricelab.cli train --demo --out models/demo.joblib``."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import clean_listings, make_demo_listings, read_table
from .model import save_bundle, train


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="pricelab", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a model and save it")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--listings", help="path to listings.csv or listings.csv.gz")
    src.add_argument("--demo", action="store_true", help="use synthetic demo data")
    t.add_argument("--out", default="models/pricelab.joblib")
    t.add_argument("--quick", action="store_true", help="smaller ensembles for a fast run")
    t.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    raw = make_demo_listings() if args.demo else read_table(args.listings)
    df, report = clean_listings(raw)
    print(f"Cleaned {report['rows_in']:,} -> {report['rows_out']:,} listings")
    bundle = train(df, seed=args.seed, quick=args.quick,
                   progress=lambda msg, frac: print(f"[{frac:5.0%}] {msg}"))
    print(bundle.leaderboard.round(2).to_string(index=False))
    print("\nTest metrics:", {k: round(v, 3) for k, v in bundle.test_metrics.items()})
    print(f"80% interval coverage on test: {bundle.coverage_test:.1%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, args.out)
    print("Saved model to", args.out)


if __name__ == "__main__":
    main()
