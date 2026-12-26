from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analysis import RecordError, evaluate, ingest_memory_copy, load_json, policy_from_record, render_report


FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


class NativeEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.completed = load_json(FIXTURES / "native-completed-synthetic.json")
        self.unavailable = load_json(FIXTURES / "native-unavailable-synthetic.json")
        self.context = load_json(FIXTURES / "synthetic-context.json")
        self.policy = policy_from_record(load_json(FIXTURES / "synthetic-policy.json"))

    def test_native_completed_envelope_preserves_producer_status_and_run_id(self):
        result = ingest_memory_copy(self.completed, source_id="filename.json")
        self.assertEqual(result.run.execution, "completed")
        self.assertEqual(result.run.errors, ())
        self.assertEqual(result.run.run_id, "native-completed-synthetic-fixture")
        self.assertEqual(result.run.origin, "synthetic")
        self.assertIn('"native_details"', result.record_json)
        self.assertIsNone(result.run.comparison_key)

    def test_producer_diagnostics_prevent_pass_even_if_status_claims_completed(self):
        record = dict(self.completed, errors=["Synthetic fixture: asynchronous completion error"])
        candidate = ingest_memory_copy(record, context=self.context)
        self.assertEqual(candidate.run.errors, ("Synthetic fixture: asynchronous completion error",))
        report = evaluate(candidate, ingest_memory_copy(self.completed, context=self.context), self.policy)
        self.assertEqual(report.acceptance, "inconclusive")
        self.assertIn("asynchronous completion error", render_report(report))

    def test_context_cannot_override_explicit_producer_status(self):
        for producer in (self.unavailable, dict(self.completed, execution_status="error")):
            with self.subTest(producer=producer), self.assertRaises(RecordError):
                ingest_memory_copy(producer, context=self.context)
        context = dict(self.context, execution="unsupported")
        with self.assertRaises(RecordError):
            ingest_memory_copy(self.completed, context=context)

    def test_unavailable_fixture_renders_unsupported_without_inventing_a_device(self):
        self.assertEqual(self.unavailable["fixture_kind"], "synthetic")
        result = ingest_memory_copy(self.unavailable)
        self.assertEqual(result.run.origin, "unavailable")
        self.assertEqual(result.run.applicable_class, "unavailable device")
        report = evaluate(result)
        self.assertEqual(report.acceptance, "unsupported")
        text = render_report(report)
        self.assertIn("origin=unavailable", text)
        self.assertIn("Synthetic fixture: CUDA backend is unavailable", text)
        self.assertIn("UNAVAILABLE", text)
        self.assertNotIn("origin=measured", text)

    def test_unavailable_origin_never_passes_with_inconsistent_numeric_samples(self):
        candidate = ingest_memory_copy(self.completed, context=self.context)
        unavailable = replace(candidate, run=replace(candidate.run, origin="unavailable"))
        result = evaluate(unavailable, unavailable, self.policy)
        self.assertEqual(result.acceptance, "inconclusive")
        self.assertIn("unavailable", " ".join(result.reasons))
        adapted = ingest_memory_copy(dict(self.completed, provenance="unavailable"), context=self.context)
        self.assertTrue(all(sample.status == "invalid" for sample in adapted.run.measurements[0].samples))
        self.assertEqual(evaluate(adapted, adapted, self.policy).acceptance, "inconclusive")

    def test_unavailable_without_producer_unsupported_status_is_inconclusive(self):
        for execution in ("completed", "error", None):
            record = dict(self.unavailable)
            if execution is None:
                del record["execution_status"]
            else:
                record["execution_status"] = execution
            with self.subTest(execution=execution):
                self.assertEqual(evaluate(ingest_memory_copy(record)).acceptance, "inconclusive")
        record = dict(self.unavailable)
        del record["execution_status"]
        result = ingest_memory_copy(record, context=dict(self.context, execution="unsupported"))
        self.assertEqual(evaluate(result).acceptance, "inconclusive")

    def test_native_metadata_types_and_unknown_statuses_are_rejected(self):
        for changes in ({"execution_status": "pass"}, {"execution_status": "unknown"},
                        {"execution_status": 1}, {"errors": "error"}, {"errors": [None]},
                        {"errors": [1]}, {"run_id": ""}, {"run_id": 7}):
            with self.subTest(changes=changes), self.assertRaises(RecordError):
                ingest_memory_copy(dict(self.completed, **changes))

    def test_empty_device_is_accepted_only_for_unavailable_origin(self):
        for origin in ("synthetic", "measured", "predicted"):
            with self.subTest(origin=origin), self.assertRaises(RecordError):
                ingest_memory_copy(dict(self.completed, device="", provenance=origin))


class LoaderBoundaryTests(unittest.TestCase):
    def test_deep_json_raises_record_error_instead_of_runtime_recursion_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "deep.json"
            depth = 10000
            path.write_text("[" * depth + "0" + "]" * depth)
            with self.assertRaises(RecordError):
                load_json(path)

    def test_deep_json_cli_returns_clean_invalid_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "deep.json"
            path.write_text("[" * 10000 + "0" + "]" * 10000)
            result = subprocess.run([sys.executable, "-m", "analysis", str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Invalid input", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_unavailable_native_cli_preserves_diagnostic_and_returns_unsupported(self):
        result = subprocess.run([sys.executable, "-m", "analysis",
                                 str(FIXTURES / "native-unavailable-synthetic.json")], cwd=ROOT,
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("Synthetic fixture: CUDA backend is unavailable", result.stdout)
        self.assertIn("unsupported", result.stdout)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
