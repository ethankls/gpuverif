"""Replay saved records; this command never starts a benchmark."""

import argparse
from pathlib import Path
import sys

from .adapters import ingest_memory_copy, policy_from_record
from .model import RecordError
from .policy import evaluate
from .report import render_report
from .validation import load_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay memory_copy 1.0 results without GPU access")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--candidate-context", type=Path)
    parser.add_argument("--baseline-context", type=Path)
    args = parser.parse_args(argv)
    if args.baseline_context is not None and args.baseline is None:
        parser.error("--baseline-context requires --baseline")
    try:
        candidate = ingest_memory_copy(
            load_json(args.candidate), source_id=args.candidate.name,
            context=load_json(args.candidate_context) if args.candidate_context is not None else None,
        )
        baseline = None
        if args.baseline is not None:
            baseline = ingest_memory_copy(
                load_json(args.baseline), source_id=args.baseline.name,
                context=load_json(args.baseline_context) if args.baseline_context is not None else None,
            )
        policy = policy_from_record(load_json(args.policy)) if args.policy is not None else None
        report = evaluate(candidate, baseline, policy)
    except RecordError as error:
        print(f"Invalid input: {str(error)!r}", file=sys.stderr)
        return 2
    print(render_report(report), end="")
    return {"pass": 0, "fail": 1, "inconclusive": 3, "unsupported": 4}[report.acceptance]


if __name__ == "__main__":
    raise SystemExit(main())
