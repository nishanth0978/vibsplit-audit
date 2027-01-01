"""Command-line entry point."""

import argparse
import csv
import json
from pathlib import Path
import sys

from .data import read_manifest
from .evaluate import Holdout, evaluate
from .simulate import simulate


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit vibration classification with whole-run splits.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run the seeded synthetic study")
    audit = commands.add_parser("evaluate", help="evaluate labeled recordings in a local manifest")
    audit.add_argument("manifest", type=Path)
    audit.add_argument(
        "--source", required=True, choices=("measured", "simulation"),
        help="declare the provenance of the manifest's signals",
    )
    audit.add_argument("--test-machine", action="append", default=[])
    audit.add_argument("--test-condition", action="append", default=[])
    audit.add_argument("--test-run", action="append", default=[])
    audit.add_argument("--compare-random", action="store_true", help="add an invalid split demonstration")
    audit.add_argument(
        "--allow-external-paths", action="store_true",
        help="allow a trusted manifest to reference paths outside its own directory",
    )
    for command in (demo, audit):
        command.add_argument("--output", type=Path, required=True, help="path for a new JSON report")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--window", type=int, default=512)
        command.add_argument("--hop", type=int, help="window stride in samples, default half the window")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be between 0 and 4294967295")
    return args


def _print_summary(report: dict) -> None:
    grouped = report["grouped_evaluation"]
    print(f"Source: {report['source']}")
    print(
        f"Grouped split: {len(grouped['train'])} train runs, "
        f"{len(grouped['test'])} test runs, {len(grouped['excluded'])} excluded runs"
    )
    print(
        f"Grouped macro F1: {grouped['run_metrics']['macro_f1']:.3f} (run), "
        f"{grouped['window_metrics']['macro_f1']:.3f} (window)"
    )
    print(
        f"Review flags: {len(grouped['test']) - grouped['review']['unflagged_runs']}"
        f"/{len(grouped['test'])} runs"
    )
    random = report.get("random_window_leakage_demo")
    if random and random["status"] == "leakage_demonstration_only":
        overlap = random["test_windows_with_overlapping_train_samples"]
        print(
            f"Leakage demonstration only: random-window macro F1 "
            f"{random['random_window_metrics']['macro_f1']:.3f}, "
            f"{overlap}/{random['test_windows']} test windows share raw samples with training"
        )
    elif random:
        print(f"Leakage demonstration skipped: {random['reason']}")


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.command == "demo":
            runs = simulate(args.seed)
            holdout = Holdout(machines=("M07",), conditions=("high",))
            source, compare = "simulation", True
        else:
            runs = read_manifest(args.manifest, allow_external_paths=args.allow_external_paths)
            holdout = Holdout(tuple(args.test_machine), tuple(args.test_condition), tuple(args.test_run))
            source, compare = args.source, args.compare_random
        report = evaluate(
            runs, holdout, size=args.window, hop=args.window // 2 if args.hop is None else args.hop,
            seed=args.seed, source=source, compare=compare,
        )
        output = json.dumps(report, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(output)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"vibsplit-audit: {exc}", file=sys.stderr)
        return 2
    _print_summary(report)
    path_display = str(args.output)
    encoding = getattr(sys.stdout, "encoding", None)
    if encoding:
        # Preserve the output stream's encoding, even when the path contains
        # characters a redirected legacy Windows stream cannot represent.
        path_display = path_display.encode(encoding, "backslashreplace").decode(encoding)
    print(f"Report: {path_display}")
    return 0
