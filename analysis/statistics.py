"""Descriptive statistics for positive timings and rates."""

from dataclasses import dataclass
import statistics

from .model import Measurement, positive_number


@dataclass(frozen=True)
class Summary:
    total: int
    valid: int
    missing: int
    invalid: int
    median: float | None
    mean: float | None
    minimum: float | None
    maximum: float | None
    stdev: float | None
    exclusions: tuple[str, ...]


def summarize(metric: Measurement) -> Summary:
    values = []
    missing = invalid = 0
    exclusions = []
    for index, sample in enumerate(metric.samples):
        if sample.status == "missing" or (sample.status == "valid" and sample.value is None):
            missing += 1
            exclusions.append(f"sample {index}: missing; {sample.reason}")
        elif sample.status == "invalid" or not positive_number(sample.value):
            invalid += 1
            exclusions.append(f"sample {index}: invalid; {sample.reason or 'expected finite positive number'}")
        else:
            values.append(sample.value)
    if not values:
        return Summary(len(metric.samples), 0, missing, invalid, None, None, None, None, None,
                       tuple(exclusions))
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = statistics.mean(ordered[middle - 1:middle + 1]) if len(ordered) % 2 == 0 else ordered[middle]
    return Summary(len(metric.samples), len(values), missing, invalid, median,
                   statistics.mean(values), min(values), max(values),
                   statistics.stdev(values) if len(values) > 1 else None, tuple(exclusions))
