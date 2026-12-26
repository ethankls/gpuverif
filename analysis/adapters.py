"""Consumer adapters for the supplied memory_copy 1.0 example and local policies."""

from dataclasses import replace
import json

from .model import Measurement, RecordError, Run, Sample
from .policy import Criterion, Policy
from .validation import ingest, validate_record


_MEMORY_COPY_V1 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["schema_version", "device", "benchmark", "unit", "samples", "validated", "provenance"],
    "properties": {
        "schema_version": {"const": "1.0"},
        "device": {"type": "string"},
        "benchmark": {"const": "memory_copy"},
        "unit": {"const": "GB/s"},
        "samples": {"type": "array", "items": {"type": ["number", "null"]}},
        "validated": {"type": "boolean"},
        "provenance": {"enum": ["measured", "synthetic", "predicted", "unavailable"]},
        "execution_status": {"enum": ["completed", "error", "unsupported"]},
        "errors": {"type": "array", "items": {"type": "string"}},
        "run_id": {"type": "string", "pattern": "\\S"},
    },
    "if": {"properties": {"provenance": {"const": "unavailable"}}},
    "else": {"properties": {"device": {"pattern": "\\S"}}},
}

_CONTEXT = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["workload", "protocol", "bandwidth_definition"],
    "properties": {
        "workload": {"type": "object", "minProperties": 1},
        "protocol": {"type": "object", "minProperties": 1},
        "bandwidth_definition": {"enum": ["payload", "effective_read_write"]},
        "execution": {"enum": ["completed", "error", "timeout", "unsupported", "unknown"]},
    },
}


def ingest_memory_copy(record: dict, *, source_id: str = "input", context: dict | None = None):
    context_json = None
    comparison_context = None
    context_execution = None
    if context is not None:
        context_json, _ = validate_record(context, _CONTEXT)
        comparison_context = json.loads(context_json)
        context_execution = comparison_context.pop("execution", None)

    def decode(value):
        producer_execution = value.get("execution_status")
        if producer_execution is not None:
            if context_execution is not None and context_execution != producer_execution:
                raise RecordError("caller context conflicts with producer execution_status")
            execution = producer_execution
        elif value["provenance"] == "unavailable":
            execution = "unknown"
        else:
            execution = context_execution or "unknown"
        comparison_key = None
        if comparison_context is not None:
            comparison_key = json.dumps({
                "device": value["device"], "benchmark": value["benchmark"], "unit": value["unit"],
                "context": comparison_context,
            }, sort_keys=True, separators=(",", ":"))
        invalid_reason = None
        if not value["validated"]:
            invalid_reason = "producer correctness validation failed"
        elif value["provenance"] == "unavailable":
            invalid_reason = "measurement provenance is unavailable"
        samples = tuple(Sample(sample, "invalid", invalid_reason) if invalid_reason else Sample(sample)
                        for sample in value["samples"])
        applicable_class = "unavailable device" if value["provenance"] == "unavailable" else value["device"]
        return Run(value.get("run_id", source_id), value["provenance"], execution, value["validated"],
                   comparison_key, applicable_class,
                   (Measurement("memory_copy.bandwidth", value["unit"], "higher", samples),),
                   errors=tuple(value.get("errors", ())))

    return replace(ingest(record, _MEMORY_COPY_V1, decode), context_json=context_json)


def policy_from_record(record: dict) -> Policy:
    if not isinstance(record, dict):
        raise RecordError("policy must be a JSON object")
    criteria = record.get("criteria")
    if not isinstance(criteria, list) or not all(isinstance(item, dict) for item in criteria):
        raise RecordError("policy criteria must be an array of objects")
    try:
        return Policy(**dict(record, criteria=tuple(Criterion(**item) for item in criteria)))
    except TypeError as error:
        raise RecordError(f"invalid policy fields: {error}") from error
