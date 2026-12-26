import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analysis import (RecordError, evaluate, ingest_memory_copy, load_json,
                      policy_from_record, render_report, summarize)


FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


class MemoryCopyTests(unittest.TestCase):
    def setUp(self):
        self.record = load_json(FIXTURES / "memory-copy-synthetic.json")
        self.context = load_json(FIXTURES / "synthetic-context.json")
        self.policy = policy_from_record(load_json(FIXTURES / "synthetic-policy.json"))
        self.baseline_record = load_json(FIXTURES / "memory-copy-baseline-synthetic.json")

    def test_exact_supplied_sample_is_synthetic_and_hand_checkable(self):
        result = ingest_memory_copy(self.record, source_id="user-example")
        self.assertEqual(result.run.origin, "synthetic")
        self.assertEqual(result.run.execution, "unknown")
        self.assertIsNone(result.run.comparison_key)
        summary = summarize(result.run.measurements[0])
        self.assertEqual(summary.valid, 3)
        self.assertEqual(summary.median, 242.1)
        self.assertAlmostEqual(summary.mean, 242.36666666666667)
        self.assertAlmostEqual(summary.maximum - summary.minimum, 2.6)
        self.assertIn("SYNTHETIC", render_report(evaluate(result)))

    def test_explicit_context_enables_simulated_comparison_and_is_preserved(self):
        candidate = ingest_memory_copy(self.record, context=self.context)
        baseline = ingest_memory_copy(self.baseline_record, context=self.context)
        result = evaluate(candidate, baseline, self.policy)
        self.assertEqual(result.acceptance, "pass")
        self.assertEqual(json.loads(candidate.context_json), self.context)
        text = render_report(result)
        self.assertIn("caller-supplied", text)
        self.assertIn("unverified", text)
        self.assertIn("synthetic simulation", text)

    def test_context_must_be_present_for_both_runs_and_matched(self):
        baseline = ingest_memory_copy(self.baseline_record, context=self.context)
        for context in (None, dict(self.context, workload={"bytes": 2048}),
                        dict(self.context, bandwidth_definition="effective_read_write")):
            with self.subTest(context=context):
                report = evaluate(ingest_memory_copy(self.record, context=context), baseline, self.policy)
                self.assertEqual(report.acceptance, "inconclusive")

    def test_protocol_context_does_not_imply_execution_completion(self):
        context = dict(self.context)
        del context["execution"]
        candidate = ingest_memory_copy(self.record, context=context)
        self.assertEqual(candidate.run.execution, "unknown")
        baseline = ingest_memory_copy(self.baseline_record, context=context)
        self.assertEqual(evaluate(candidate, baseline, self.policy).acceptance, "inconclusive")

    def test_schema_version_required_fields_and_semantics_fail_closed(self):
        cases = []
        for key in self.record:
            case = dict(self.record)
            del case[key]
            cases.append(case)
        cases += [dict(self.record, schema_version="2.0"), dict(self.record, validated=1),
                  dict(self.record, samples=[True]), dict(self.record, samples=["fast"]),
                  dict(self.record, unit="GiB/s"), dict(self.record, benchmark="gemm"),
                  dict(self.record, provenance="unknown")]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(RecordError):
                ingest_memory_copy(record)

    def test_null_and_nonpositive_samples_are_explicit_missing_or_invalid(self):
        result = ingest_memory_copy(dict(self.record, samples=[None, -1, 0, 1]))
        summary = summarize(result.run.measurements[0])
        self.assertEqual((summary.valid, summary.missing, summary.invalid), (1, 1, 2))
        self.assertEqual(summary.median, 1)
        self.assertEqual(evaluate(result).acceptance, "inconclusive")

    def test_failed_correctness_never_counts_numeric_samples_as_valid_work(self):
        result = ingest_memory_copy(dict(self.record, validated=False))
        summary = summarize(result.run.measurements[0])
        self.assertEqual((summary.valid, summary.invalid), (0, 3))
        self.assertIsNone(summary.median)
        self.assertEqual(json.loads(result.record_json)["samples"], [241.2, 243.8, 242.1])
        self.assertIn("producer correctness validation failed", render_report(evaluate(result)))

    def test_incomplete_or_ambiguous_context_is_rejected(self):
        for context in ({}, {"protocol": {}}, dict(self.context, workload={}),
                        dict(self.context, protocol=[]), dict(self.context, bandwidth_definition="unknown"),
                        dict(self.context, execution="pass")):
            with self.subTest(context=context), self.assertRaises(RecordError):
                ingest_memory_copy(self.record, context=context)

    def test_unsupported_version_never_guesses_migration(self):
        with self.assertRaises(RecordError):
            ingest_memory_copy(dict(self.record, schema_version=1.0))

    def test_policy_parser_rejects_bad_shape_and_huge_tolerance(self):
        record = load_json(FIXTURES / "synthetic-policy.json")
        huge = dict(record, criteria=[dict(record["criteria"][0], max_regression=10**1000)])
        for invalid in ([], {}, dict(record, criteria=[{}]), dict(record, unknown=True), huge):
            with self.subTest(invalid=invalid), self.assertRaises(RecordError):
                policy_from_record(invalid)


class CliTests(unittest.TestCase):
    def run_cli(self, *arguments):
        return subprocess.run([sys.executable, "-m", "analysis", *map(str, arguments)],
                              cwd=ROOT, text=True, capture_output=True, timeout=10)

    def test_summary_path_is_deterministic_and_inconclusive(self):
        path = FIXTURES / "memory-copy-synthetic.json"
        first = self.run_cli(path)
        second = self.run_cli(path)
        self.assertEqual(first.returncode, 3, first.stderr)
        self.assertEqual(first.stdout, second.stdout)
        self.assertIn("median=242.1", first.stdout)
        self.assertIn("execution=unknown", first.stdout)
        self.assertIn("SYNTHETIC", first.stdout)

    def test_replay_runs_production_adapter_and_policy(self):
        result = self.run_cli(FIXTURES / "memory-copy-synthetic.json", "--baseline",
                              FIXTURES / "memory-copy-baseline-synthetic.json", "--policy",
                              FIXTURES / "synthetic-policy.json", "--candidate-context",
                              FIXTURES / "synthetic-context.json", "--baseline-context",
                              FIXTURES / "synthetic-context.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Acceptance (synthetic simulation): pass", result.stdout)
        self.assertIn("Expected threshold=225", result.stdout)
        self.assertIn("Observed median=242.1", result.stdout)

    def test_invalid_input_is_clean_error_without_traceback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"schema_version":"future"}')
            result = self.run_cli(path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid input", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
