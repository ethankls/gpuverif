"""Deterministic plain-text reports with escaped producer text."""

import json

from .policy import Report
from .statistics import summarize


def _quoted(value):
    return json.dumps(value, ensure_ascii=True)


def _number(value):
    return "unavailable" if value is None else format(value, ".9g")


def render_report(report: Report) -> str:
    runs = (("Candidate", report.candidate),) if report.baseline is None else (
        ("Candidate", report.candidate), ("Baseline", report.baseline)
    )
    origins = {evidence.run.origin for _, evidence in runs}
    lines = ["GPU performance acceptance report"]
    if "synthetic" in origins:
        lines.append("SYNTHETIC simulation. These samples are not physical GPU evidence.")
    if "predicted" in origins:
        lines.append("PREDICTED values. Predictions cannot establish acceptance.")
    if "unavailable" in origins:
        lines.append("UNAVAILABLE measurements. No usable benchmark evidence was reported.")
    scope = "synthetic simulation" if origins == {"synthetic"} else "supplied evidence"
    lines.append(f"Acceptance ({scope}): {report.acceptance}")
    lines.append("This report does not establish contractual compliance.")
    for label, evidence in runs:
        run = evidence.run
        lines.extend((f"{label} run: {_quoted(run.run_id)}; origin={run.origin}; execution={run.execution}; correctness={run.validated}",
                      f"Raw-record artifact: {evidence.artifact_id}",
                      f"Comparison context: {_quoted(run.comparison_key)}; class={_quoted(run.applicable_class)}",
                      "Telemetry: missing" if run.telemetry is None else f"Telemetry: {_quoted(run.telemetry)}"))
        if evidence.context_json is not None:
            lines.append(f"External context (caller-supplied, unverified): {_quoted(evidence.context_json)}")
        for error in run.errors:
            lines.append(f"Execution error: {_quoted(error)}")
        for metric in run.measurements:
            summary = summarize(metric)
            lines.append(f"Metric {_quoted(metric.name)} [{_quoted(metric.unit)}], {metric.direction} is better")
            lines.append(f"  Samples total={summary.total}; valid={summary.valid}; missing={summary.missing}; invalid={summary.invalid}")
            lines.append(f"  Derived median={_number(summary.median)}; mean={_number(summary.mean)}; min={_number(summary.minimum)}; max={_number(summary.maximum)}; sample stdev={_number(summary.stdev)}")
            for exclusion in summary.exclusions:
                lines.append(f"  Excluded from descriptive statistics: {_quoted(exclusion)}")
    if report.policy is None:
        lines.append("Policy: missing; no acceptance criterion was applied")
    else:
        policy = report.policy
        lines.append(f"Policy version={_quoted(policy.version)}; source={_quoted(policy.source)}; class={_quoted(policy.applicable_class)}")
        lines.append(f"Minimum samples per run={policy.minimum_samples}; required telemetry={policy.require_telemetry}")
        for criterion in policy.criteria:
            adjustment = "1 -" if criterion.operator == ">=" else "1 +"
            lines.append(f"Required {_quoted(criterion.metric)} [{_quoted(criterion.unit)}]: candidate {criterion.operator} baseline * ({adjustment} {criterion.max_regression}); max regression fraction={criterion.max_regression}")
        lines.append("Variation method: observed min/max ratio envelope across both runs; no confidence or tail claim")
    for reason in report.reasons:
        lines.append(f"Evidence limitation: {_quoted(reason)}")
    for decision in report.decisions:
        lines.append(f"Decision {_quoted(decision.metric)}: {decision.acceptance}; {_quoted(decision.reason)}")
        lines.append(f"  Expected threshold={_number(decision.expected)}; Observed median={_number(decision.observed)}; relative change={_number(decision.relative_change)}")
    lines.append("Limitations: observed sample ranges do not quantify future performance or statistical significance.")
    lines.append("Next diagnostic: collect valid matched baseline/candidate samples and verify the workload, protocol, provenance, and policy.")
    return "\n".join(lines) + "\n"
