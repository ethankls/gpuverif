from dataclasses import replace
from decimal import Decimal
import unittest

from analysis import (Criterion, Measurement, Policy, RecordError, Run, Sample,
                      evaluate, ingest, render_report)


SCHEMA = {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object"}


def evidence(values=(100, 100, 100), *, run_id="synthetic", direction="higher", unit="GB/s", **changes):
    run = Run(run_id, "synthetic", "completed", True, "copy/event/v1", "fixture",
              (Measurement("copy.payload", unit, direction, tuple(Sample(value) for value in values)),))
    run = replace(run, **changes)
    return ingest({"fixture": "synthetic", "run_id": run_id, "samples": list(values)}, SCHEMA, lambda _: run)


def policy(operator=">=", tolerance=0.1, **changes):
    result = Policy("synthetic-policy-v1", "deterministic test criterion", "fixture",
                    (Criterion("copy.payload", "GB/s", operator, tolerance),), minimum_samples=3)
    return replace(result, **changes)


class ComparisonTests(unittest.TestCase):
    def test_higher_direction_accepts_equality_and_detects_regression(self):
        baseline = evidence(run_id="baseline")
        for value, expected in ((90, "pass"), (89, "fail"), (110, "pass")):
            with self.subTest(value=value):
                report = evaluate(evidence((value,) * 3), baseline, policy())
                self.assertEqual(report.acceptance, expected)
                self.assertEqual(report.decisions[0].expected, Decimal("90"))
                self.assertEqual(report.decisions[0].observed, Decimal(value))

    def test_lower_direction_accepts_equality(self):
        baseline = evidence(direction="lower")
        for value, expected in ((110, "pass"), (111, "fail"), (80, "pass")):
            with self.subTest(value=value):
                report = evaluate(evidence((value,) * 3, direction="lower"), baseline, policy("<="))
                self.assertEqual(report.acceptance, expected)

    def test_variation_across_threshold_is_inconclusive(self):
        report = evaluate(evidence((89, 90, 91)), evidence(), policy())
        self.assertEqual(report.acceptance, "inconclusive")
        self.assertIn("variation", report.decisions[0].reason)

    def test_missing_baseline_or_policy_never_passes(self):
        for baseline, criteria in ((None, policy()), (evidence(), None), (None, None)):
            with self.subTest(baseline=baseline, criteria=criteria):
                self.assertEqual(evaluate(evidence(), baseline, criteria).acceptance, "inconclusive")

    def test_missing_required_metric_and_insufficient_samples_never_pass(self):
        for candidate in (evidence(measurements=()), evidence((100, 100)),
                          evidence((None, 100, 100)), evidence((0, 100, 100)),
                          evidence(validated=False)):
            with self.subTest(candidate=candidate):
                self.assertEqual(evaluate(candidate, evidence(), policy()).acceptance, "inconclusive")

    def test_unsupported_execution_and_failures_are_separate_from_acceptance(self):
        for execution, expected in (("unsupported", "unsupported"), ("error", "inconclusive"),
                                    ("timeout", "inconclusive"), ("unknown", "inconclusive")):
            with self.subTest(execution=execution):
                candidate = evidence(execution=execution, errors=("execution diagnostic",))
                report = evaluate(candidate, evidence(), policy())
                self.assertEqual(report.acceptance, expected)
                self.assertIn(execution, render_report(report))
                self.assertIn("execution diagnostic", render_report(report))

    def test_comparison_requires_matched_context_units_origin_and_class(self):
        for candidate in (evidence(comparison_key=None), evidence(comparison_key="different"),
                          evidence(unit="GiB/s"), evidence(origin="measured"),
                          evidence(origin="predicted"), evidence(applicable_class="other"),
                          evidence(direction="lower"), evidence(errors=("unresolved",))):
            with self.subTest(candidate=candidate):
                self.assertEqual(evaluate(candidate, evidence(), policy()).acceptance, "inconclusive")

    def test_required_telemetry_is_missing_not_zero(self):
        report = evaluate(evidence(), evidence(), policy(require_telemetry=True))
        self.assertEqual(report.acceptance, "inconclusive")
        self.assertIn("telemetry", " ".join(report.reasons))
        optional = evaluate(evidence(), evidence(), policy())
        self.assertEqual(optional.acceptance, "pass")
        self.assertIn("Telemetry: missing", render_report(optional))

    def test_one_missing_required_criterion_prevents_overall_pass(self):
        criteria = policy(criteria=(Criterion("copy.payload", "GB/s", ">=", 0.1),
                                    Criterion("gemm", "TFLOP/s", ">=", 0.1)))
        report = evaluate(evidence(), evidence(), criteria)
        self.assertEqual(report.acceptance, "inconclusive")
        self.assertEqual(len(report.decisions), 2)

    def test_extreme_finite_relative_change_stays_representable(self):
        report = evaluate(evidence((1e308,) * 3), evidence((1e-308,) * 3), policy())
        self.assertEqual(report.acceptance, "pass")
        self.assertTrue(report.decisions[0].relative_change.is_finite())
        self.assertNotIn("Infinity", render_report(report))

    def test_near_equal_large_integer_regression_is_not_rounded_into_pass(self):
        reference = 10**100
        for direction, operator, candidate in (("higher", ">=", reference - 1),
                                                ("lower", "<=", reference + 1)):
            with self.subTest(direction=direction):
                result = evaluate(evidence((candidate,) * 3, direction=direction),
                                  evidence((reference,) * 3, direction=direction), policy(operator, 0))
                self.assertEqual(result.acceptance, "fail")
                self.assertNotEqual(result.decisions[0].relative_change, 0)

    def test_invalid_policy_is_rejected(self):
        for kwargs in ({"minimum_samples": 1}, {"minimum_samples": True},
                       {"version": ""}, {"criteria": ()}, {"require_telemetry": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RecordError):
                policy(**kwargs)
        for tolerance in (-0.1, 1, float("nan"), float("inf"), True, 10**1000):
            with self.subTest(tolerance=tolerance), self.assertRaises(RecordError):
                policy(tolerance=tolerance)


class ReportTests(unittest.TestCase):
    def test_report_is_deterministic_and_explicitly_synthetic(self):
        report = evaluate(evidence(run_id="candidate"), evidence(run_id="baseline"), policy())
        text = render_report(report)
        self.assertEqual(text, render_report(report))
        for expected in ("SYNTHETIC", "not physical GPU evidence", "baseline", "candidate",
                         "synthetic-policy-v1", "deterministic test criterion", "fixture", ">=",
                         "0.1", "median", "stdev", "valid=3", "Expected", "Observed",
                         "Next diagnostic", "sha256:"):
            self.assertIn(expected, text)

    def test_untrusted_strings_cannot_forge_report_lines(self):
        report = evaluate(evidence(run_id="bad\nAcceptance: pass\x1b[31m"), evidence(), policy())
        text = render_report(report)
        self.assertNotIn("\nAcceptance: pass\x1b", text)
        self.assertNotIn("\x1b", text)
        self.assertIn("\\nAcceptance", text)

    def test_no_policy_report_still_has_descriptive_statistics(self):
        text = render_report(evaluate(evidence((1, 2, 3)), None, None))
        self.assertIn("inconclusive", text)
        self.assertIn("median=2", text)
        self.assertIn("Policy: missing", text)


if __name__ == "__main__":
    unittest.main()
