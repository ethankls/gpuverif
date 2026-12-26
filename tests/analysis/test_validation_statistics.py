import json
import math
from pathlib import Path
import unittest

from analysis import Measurement, RecordError, Run, Sample, ingest, load_json, summarize


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "required": ["version"],
            "properties": {"version": {"const": "fixture-v1"}},
        }
        self.record = {"version": "fixture-v1"}
        self.run = Run("synthetic-1", "synthetic", "completed", True,
                       "copy-payload/1024/event/v1", "fixture", ())

    def test_schema_failure_prevents_decoder(self):
        called = []
        with self.assertRaises(RecordError) as caught:
            ingest({"version": "unknown"}, self.schema,
                   lambda record: called.append(record))
        self.assertEqual(called, [])
        self.assertIn("/version", str(caught.exception))

    def test_schema_and_raw_record_are_retained(self):
        evidence = ingest(self.record, self.schema, lambda _: self.run)
        self.assertEqual(json.loads(evidence.record_json), self.record)
        self.assertEqual(json.loads(evidence.schema_json), self.schema)
        self.assertEqual(evidence.run, self.run)
        self.assertTrue(evidence.artifact_id.startswith("sha256:"))

    def test_unknown_dialect_and_invalid_schema_are_rejected(self):
        for schema in ({"type": "object"}, {"$schema": "unknown"},
                       dict(self.schema, type=42), {"$schema": []},
                       {"$schema": {}}, {"$schema": 1}, {"$schema": ""}):
            with self.subTest(schema=schema), self.assertRaises(RecordError):
                ingest(self.record, schema, lambda _: self.run)

    def test_malformed_dialect_prevents_decoder(self):
        called = []
        for dialect in ([], {}, 1, ""):
            with self.subTest(dialect=dialect), self.assertRaises(RecordError):
                ingest({}, {"$schema": dialect}, lambda value: called.append(value))
        self.assertEqual(called, [])

    def test_in_memory_json_is_not_silently_coerced(self):
        cycle = {}
        cycle["self"] = cycle
        for record in ({1: "numeric key"}, {"nested": {1: "numeric key"}}, {"array": (1, 2)}, cycle):
            with self.subTest(record=record), self.assertRaises(RecordError):
                ingest(record, self.schema, lambda _: self.run)

    def test_external_references_are_rejected_before_decode(self):
        for ref in ("https://example.invalid/schema", "file:///etc/passwd", "other.json"):
            schema = dict(self.schema, definitions={"unused": {"$ref": ref}})
            with self.subTest(ref=ref), self.assertRaises(RecordError):
                ingest(self.record, schema, lambda _: self.run)

    def test_local_references_work(self):
        schema = dict(self.schema, properties={"version": {"$ref": "#/definitions/version"}},
                      definitions={"version": {"const": "fixture-v1"}})
        self.assertEqual(ingest(self.record, schema, lambda _: self.run).run, self.run)

    def test_non_json_objects_and_nonfinite_records_are_rejected(self):
        for value in (math.nan, math.inf, {1, 2}):
            with self.subTest(value=value), self.assertRaises(RecordError):
                ingest(dict(self.record, value=value), self.schema, lambda _: self.run)

    def test_decoder_must_return_domain_run(self):
        with self.assertRaises(RecordError):
            ingest(self.record, self.schema, lambda _: self.record)

    def test_strict_file_loader_rejects_duplicate_keys_and_nonfinite(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            for content in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '{'):
                path.write_text(content)
                with self.subTest(content=content), self.assertRaises(RecordError):
                    load_json(path)

    def test_domain_types_reject_untyped_states_and_duplicates(self):
        for kwargs in ({"origin": "fabricated"}, {"validated": 1},
                       {"execution": "pass"}, {"comparison_key": ""},
                       {"measurements": []},
                       {"measurements": (Measurement("copy", "GB/s", "higher", ()),) * 2}):
            arguments = dict(run_id="test", origin="synthetic", execution="completed",
                             validated=True, comparison_key="matched", applicable_class="fixture",
                             measurements=())
            arguments.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(RecordError):
                Run(**arguments)


class StatisticsTests(unittest.TestCase):
    def metric(self, values):
        return Measurement("copy.payload", "GB/s", "higher", tuple(Sample(v) for v in values))

    def test_hand_checkable_summary(self):
        result = summarize(self.metric([1, 2, 3]))
        self.assertEqual((result.total, result.valid, result.missing, result.invalid), (3, 3, 0, 0))
        self.assertEqual((result.median, result.mean, result.minimum, result.maximum, result.stdev),
                         (2, 2, 1, 3, 1))

    def test_invalid_missing_and_failed_samples_remain_visible(self):
        metric = Measurement("copy.payload", "GB/s", "higher", (
            Sample(2), Sample(None), Sample(0), Sample(-1), Sample(True), Sample(math.nan),
            Sample(math.inf), Sample(999, "invalid", "validation failed"), Sample("bad"),
        ))
        result = summarize(metric)
        self.assertEqual((result.total, result.valid, result.missing, result.invalid), (9, 1, 1, 7))
        self.assertEqual(result.median, 2)
        self.assertIsNone(result.stdev)
        self.assertEqual(len(result.exclusions), 8)
        self.assertEqual(metric.samples[7].value, 999)
        self.assertIn("validation failed", " ".join(result.exclusions))

    def test_empty_and_all_invalid_have_no_fabricated_zero_summary(self):
        for values in ([], [None, 0, -1]):
            result = summarize(self.metric(values))
            self.assertIsNone(result.median)
            self.assertIsNone(result.mean)
            self.assertIsNone(result.minimum)
            self.assertIsNone(result.maximum)
            self.assertIsNone(result.stdev)

    def test_large_finite_samples_have_finite_aggregates(self):
        result = summarize(self.metric([1e308, 1e308]))
        self.assertEqual(result.median, 1e308)
        self.assertEqual(result.mean, 1e308)
        self.assertEqual(result.stdev, 0)

    def test_measurement_metadata_cannot_change_semantics_silently(self):
        for arguments in (("copy", "", "higher", ()), ("copy", "GB/s", "fast", ())):
            with self.subTest(arguments=arguments), self.assertRaises(RecordError):
                Measurement(*arguments)


if __name__ == "__main__":
    unittest.main()
