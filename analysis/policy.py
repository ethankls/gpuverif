"""Explicit relative-regression policy evaluation using observed sample ranges."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math

from .model import RecordError, _text
from .statistics import summarize
from .validation import Evidence


@dataclass(frozen=True)
class Criterion:
    metric: str
    unit: str
    operator: str
    max_regression: float

    def __post_init__(self):
        _text(self.metric, "criterion metric")
        _text(self.unit, "criterion unit")
        if self.operator not in (">=", "<="):
            raise RecordError("criterion operator must be >= or <=")
        if isinstance(self.max_regression, bool) or not isinstance(self.max_regression, (int, float)):
            raise RecordError("max_regression must be a finite fraction")
        if not 0 <= self.max_regression < 1 or not math.isfinite(self.max_regression):
            raise RecordError("max_regression must be in [0, 1)")


@dataclass(frozen=True)
class Policy:
    version: str
    source: str
    applicable_class: str
    criteria: tuple[Criterion, ...]
    minimum_samples: int = 3
    require_telemetry: bool = False

    def __post_init__(self):
        for name in ("version", "source", "applicable_class"):
            _text(getattr(self, name), "policy " + name)
        if not isinstance(self.criteria, tuple) or not self.criteria or not all(
            isinstance(criterion, Criterion) for criterion in self.criteria
        ):
            raise RecordError("policy requires a nonempty tuple of Criterion values")
        names = [criterion.metric for criterion in self.criteria]
        if len(names) != len(set(names)):
            raise RecordError("policy contains duplicate metric criteria")
        if type(self.minimum_samples) is not int or self.minimum_samples < 2:
            raise RecordError("minimum_samples must be an integer >= 2")
        if type(self.require_telemetry) is not bool:
            raise RecordError("require_telemetry must be a boolean")


@dataclass(frozen=True)
class Decision:
    metric: str
    acceptance: str
    reason: str
    expected: Decimal | None = None
    observed: Decimal | None = None
    relative_change: Decimal | None = None


@dataclass(frozen=True)
class Report:
    candidate: Evidence
    baseline: Evidence | None
    policy: Policy | None
    acceptance: str
    decisions: tuple[Decision, ...]
    reasons: tuple[str, ...]


def _compare(criterion, candidate, baseline, minimum_samples):
    if candidate is None or baseline is None:
        return Decision(criterion.metric, "inconclusive", "required metric missing")
    if candidate.unit != baseline.unit or candidate.unit != criterion.unit:
        return Decision(criterion.metric, "inconclusive", "unit mismatch; no implicit conversion")
    expected_direction = "higher" if criterion.operator == ">=" else "lower"
    if candidate.direction != baseline.direction or candidate.direction != expected_direction:
        return Decision(criterion.metric, "inconclusive", "metric direction and operator do not match")
    observed = summarize(candidate)
    reference = summarize(baseline)
    if any(summary.missing or summary.invalid for summary in (observed, reference)):
        return Decision(criterion.metric, "inconclusive", "missing or invalid samples")
    if min(observed.valid, reference.valid) < minimum_samples:
        return Decision(criterion.metric, "inconclusive", "insufficient samples")
    tolerance = Fraction(str(criterion.max_regression))
    observed_median = Fraction(str(observed.median))
    reference_median = Fraction(str(reference.median))
    best_ratio = Fraction(str(observed.maximum)) / Fraction(str(reference.minimum))
    worst_ratio = Fraction(str(observed.minimum)) / Fraction(str(reference.maximum))
    if criterion.operator == ">=":
        factor = 1 - tolerance
        acceptance = "pass" if worst_ratio >= factor else "fail" if best_ratio < factor else "inconclusive"
    else:
        factor = 1 + tolerance
        acceptance = "pass" if best_ratio <= factor else "fail" if worst_ratio > factor else "inconclusive"
    exact_change = (observed_median - reference_median) / reference_median
    exact_expected = reference_median * factor
    with localcontext() as context:
        context.prec = 50
        change = Decimal(exact_change.numerator) / Decimal(exact_change.denominator)
        expected = Decimal(exact_expected.numerator) / Decimal(exact_expected.denominator)
        observed_display = Decimal(str(observed.median))
    reason = ("observed variation crosses the policy threshold" if acceptance == "inconclusive"
              else "entire observed range meets the criterion" if acceptance == "pass"
              else "entire observed range violates the criterion")
    return Decision(criterion.metric, acceptance, reason, expected, observed_display, change)


def evaluate(candidate: Evidence, baseline: Evidence | None = None, policy: Policy | None = None) -> Report:
    runs = (("candidate", candidate),) if baseline is None else (("candidate", candidate), ("baseline", baseline))
    reasons = []
    for label, evidence in runs:
        run = evidence.run
        if run.execution == "unsupported":
            return Report(candidate, baseline, policy, "unsupported", (), (f"{label} capability unsupported",))
        if run.execution != "completed":
            reasons.append(f"{label} execution is {run.execution}")
        if not run.validated:
            reasons.append(f"{label} correctness validation did not pass")
        if run.errors:
            reasons.append(f"{label} has unresolved execution errors")
        if run.origin == "predicted":
            reasons.append(f"{label} is predicted, not measured or a synthetic simulation")
        if run.origin == "unavailable":
            reasons.append(f"{label} measurement provenance is unavailable")
        if run.comparison_key is None:
            reasons.append(f"{label} comparison context missing")
        if any(summary.invalid or summary.missing for summary in map(summarize, run.measurements)):
            reasons.append(f"{label} has invalid or missing samples")
        if policy is not None:
            if run.applicable_class != policy.applicable_class:
                reasons.append(f"{label} does not match policy class")
            if policy.require_telemetry and run.telemetry is None:
                reasons.append(f"{label} required telemetry missing")
    if baseline is None:
        reasons.append("baseline missing")
    else:
        if candidate.run.comparison_key != baseline.run.comparison_key:
            reasons.append("workload/protocol comparison context mismatch")
        if candidate.run.origin != baseline.run.origin:
            reasons.append("measurement origins differ")
    if policy is None:
        reasons.append("explicit policy missing")
    if reasons:
        return Report(candidate, baseline, policy, "inconclusive", (), tuple(reasons))
    candidate_metrics = {metric.name: metric for metric in candidate.run.measurements}
    baseline_metrics = {metric.name: metric for metric in baseline.run.measurements}
    decisions = tuple(_compare(criterion, candidate_metrics.get(criterion.metric),
                               baseline_metrics.get(criterion.metric), policy.minimum_samples)
                      for criterion in policy.criteria)
    statuses = {decision.acceptance for decision in decisions}
    acceptance = "inconclusive" if "inconclusive" in statuses else "fail" if "fail" in statuses else "pass"
    return Report(candidate, baseline, policy, acceptance, decisions, ())
