"""Internal analysis values, independent of any producer's wire schema."""

from dataclasses import dataclass
import math


class RecordError(ValueError):
    """A record, schema, adapter result, or policy is not supported."""


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise RecordError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class Sample:
    value: object
    status: str = "valid"
    reason: str = ""

    def __post_init__(self):
        if self.status not in ("valid", "missing", "invalid"):
            raise RecordError("sample status must be valid, missing, or invalid")
        if not isinstance(self.reason, str):
            raise RecordError("sample reason must be a string")


@dataclass(frozen=True)
class Measurement:
    name: str
    unit: str
    direction: str
    samples: tuple[Sample, ...]

    def __post_init__(self):
        _text(self.name, "metric name")
        _text(self.unit, "metric unit")
        if self.direction not in ("higher", "lower"):
            raise RecordError("metric direction must be higher or lower")
        if not isinstance(self.samples, tuple) or not all(isinstance(s, Sample) for s in self.samples):
            raise RecordError("samples must be a tuple of Sample values")


@dataclass(frozen=True)
class Run:
    run_id: str
    origin: str
    execution: str
    validated: bool
    comparison_key: str | None
    applicable_class: str
    measurements: tuple[Measurement, ...]
    telemetry: str | None = None
    errors: tuple[str, ...] = ()

    def __post_init__(self):
        _text(self.run_id, "run ID")
        if self.origin not in ("measured", "synthetic", "predicted", "unavailable"):
            raise RecordError("origin must be measured, synthetic, predicted, or unavailable")
        if self.execution not in ("completed", "error", "timeout", "unsupported", "unknown"):
            raise RecordError("unsupported execution status")
        if type(self.validated) is not bool:
            raise RecordError("validation outcome must be a boolean")
        if self.comparison_key is not None:
            _text(self.comparison_key, "comparison key")
        _text(self.applicable_class, "applicable class")
        if not isinstance(self.measurements, tuple) or not all(
            isinstance(metric, Measurement) for metric in self.measurements
        ):
            raise RecordError("measurements must be a tuple of Measurement values")
        names = [metric.name for metric in self.measurements]
        if len(names) != len(set(names)):
            raise RecordError("duplicate metric name")
        if self.telemetry is not None:
            _text(self.telemetry, "telemetry description")
        if not isinstance(self.errors, tuple) or not all(isinstance(error, str) for error in self.errors):
            raise RecordError("errors must be a tuple of strings")


def positive_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False
