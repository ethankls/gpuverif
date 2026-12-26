"""Offline JSON Schema validation before producer-specific decoding."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

from jsonschema import FormatChecker, RefResolver, validators
from jsonschema.exceptions import SchemaError, RefResolutionError

from .model import RecordError, Run


def _reject_constant(value):
    raise RecordError(f"non-finite JSON number {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RecordError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json_text(value):
    try:
        encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise RecordError(f"invalid JSON value: {error}") from error
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise RecordError("JSON object keys must be strings")
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise RecordError("value is not a JSON object, array, or scalar")
    return encoded


def load_json(path: str | Path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"),
                           parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        _json_text(value)
        return value
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        raise RecordError(f"cannot load JSON: {error}") from error


class _OfflineResolver(RefResolver):
    def resolve_remote(self, uri):
        raise RecordError("external schema references are unsupported")


def _check_references(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("$ref", "$dynamicRef", "$recursiveRef") and (
                not isinstance(child, str) or not child.startswith("#")
            ):
                raise RecordError("only local fragment schema references are supported")
            _check_references(child)
    elif isinstance(value, list):
        for child in value:
            _check_references(child)


@dataclass(frozen=True)
class Evidence:
    run: Run
    record_json: str
    schema_json: str
    context_json: str | None = None

    @property
    def artifact_id(self):
        return "sha256:" + hashlib.sha256(self.record_json.encode("utf-8")).hexdigest()


def validate_record(record: dict, schema: dict) -> tuple[str, str]:
    record_json = _json_text(record)
    schema_json = _json_text(schema)
    if not isinstance(record, dict) or not isinstance(schema, dict):
        raise RecordError("record and schema must be JSON objects")
    if not isinstance(schema.get("$schema"), str):
        raise RecordError("schema must declare its JSON Schema dialect")
    validator_type = validators.validator_for(schema, default=None)
    if validator_type is None:
        raise RecordError("unsupported JSON Schema dialect")
    _check_references(schema)
    try:
        validator_type.check_schema(schema)
        validator = validator_type(
            schema, resolver=_OfflineResolver.from_schema(schema), format_checker=FormatChecker()
        )
        errors = sorted(validator.iter_errors(record), key=lambda e: tuple(str(p) for p in e.path))
    except (SchemaError, RefResolutionError, RecursionError) as error:
        raise RecordError(f"invalid or unresolved schema: {error}") from error
    if errors:
        details = []
        for error in errors:
            pointer = "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in error.path)
            details.append(f"{pointer}: {error.message}")
        raise RecordError("schema validation failed: " + "; ".join(details))
    return record_json, schema_json


def ingest(record: dict, schema: dict, decode: Callable[[dict], Run]) -> Evidence:
    record_json, schema_json = validate_record(record, schema)
    try:
        run = decode(json.loads(record_json))
    except (ValueError, TypeError, KeyError) as error:
        raise RecordError(f"adapter failed: {error}") from error
    if not isinstance(run, Run):
        raise RecordError("adapter must return a Run")
    return Evidence(run, record_json, schema_json)
