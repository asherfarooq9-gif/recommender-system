"""Serve reproducible recommendations and evaluations from the command line."""

import argparse
import csv
import json
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
from importlib.resources import as_file, files
from pathlib import Path

from .data import load_catalog, load_interactions, parse_timestamp
from .evaluation import evaluate
from .model import STRATEGIES, HybridRecommender

DEMO_CUTOFF = "2025-03-01T00:00:00Z"


def _default_json(value):
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"unsupported JSON result type: {type(value).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="recommend")
    parser.add_argument("--catalog", type=Path, help="CSV catalogue path")
    parser.add_argument("--events", type=Path, help="CSV interaction path")
    commands = parser.add_subparsers(dest="command", required=True)

    rank = commands.add_parser("rank", help="Recommend to a warm or cold user")
    rank.add_argument("--user", required=True)
    rank.add_argument("--strategy", choices=STRATEGIES, default="hybrid")
    rank.add_argument("--seed-item", action="append", default=[])
    rank.add_argument("--before", help="Use only events strictly before this timestamp")
    rank.add_argument("--k", type=int, default=5)

    evaluation = commands.add_parser("evaluate", help="Compare offline ranking baselines")
    evaluation.add_argument("--cutoff", help=f"Global holdout start. Demo default: {DEMO_CUTOFF}")
    evaluation.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if bool(args.catalog) != bool(args.events):
        parser.error("provide both --catalog and --events, or omit both for the synthetic demo")
    if args.command == "evaluate" and args.catalog and not args.cutoff:
        parser.error("evaluation of custom data requires --cutoff")
    try:
        with ExitStack() as stack:
            data = files("recommender_system.demo_data")
            catalog_path = args.catalog or stack.enter_context(
                as_file(data.joinpath("catalog.csv"))
            )
            events_path = args.events or stack.enter_context(as_file(data.joinpath("events.csv")))
            catalog = load_catalog(catalog_path)
            events = load_interactions(events_path, catalog)

        if args.command == "evaluate":
            report = evaluate(
                catalog, events, cutoff=parse_timestamp(args.cutoff or DEMO_CUTOFF), k=args.k
            )
        else:
            if args.before:
                before = parse_timestamp(args.before)
                events = [event for event in events if event.timestamp < before]
            model = HybridRecommender(catalog, events)
            report = {
                "strategy": args.strategy,
                "recommendations": model.recommend(
                    args.user, strategy=args.strategy, seed_items=args.seed_item, k=args.k
                ),
            }
        report["dataset"] = "provided_csv" if args.catalog else "synthetic_demo"
        print(json.dumps(report, default=_default_json, indent=2))
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
