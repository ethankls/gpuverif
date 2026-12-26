#!/usr/bin/env python3
"""Render a saved memory-copy record without importing or launching CUDA."""
import json
import math
import statistics
import sys


def summarize(record):
    if record.get("schema_version") != "1.0":
        raise ValueError("unsupported schema_version")
    if record.get("benchmark") != "memory_copy" or record.get("unit") != "GB/s":
        raise ValueError("expected memory_copy in GB/s")
    if record.get("validated") is not True:
        raise ValueError("record is not validated")
    samples = record.get("samples")
    if not isinstance(samples, list) or not samples or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
        for x in samples
    ):
        raise ValueError("samples must contain finite positive rates")
    if not isinstance(record.get("device"), str) or not isinstance(record.get("provenance"), str):
        raise ValueError("device and provenance must be strings")
    return (f"{record['device']}: median {statistics.median(samples):.3f} GB/s payload; "
            f"range {min(samples):.3f}..{max(samples):.3f}; n={len(samples)}; "
            f"provenance={record['provenance']}; acceptance=inconclusive")


if __name__ == "__main__":
    try:
        with open(sys.argv[1], encoding="utf-8") as source:
            print(summarize(json.load(source)))
    except (ValueError, OSError, IndexError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
