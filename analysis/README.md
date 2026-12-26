# Benchmark analysis reference

This CPU-only component validates saved benchmark records, derives descriptive statistics,
compares matched runs against explicit regression criteria, and renders plain-text reports.
It never starts a benchmark or accesses CUDA. Python 3.10 or later and `jsonschema` are required.
The current test environment is Python 3.12.3 with `jsonschema` 4.10.3. Dependencies are declared
in `analysis/requirements.txt`; tests use the standard-library `unittest` runner.

## Producer format

`ingest_memory_copy(record, source_id="input", context=None)` consumes the user-supplied
`memory_copy` version `1.0` example format. This is a consumer adapter, not a change to a shared
schema. Its required fields are:

| Field | Supported value |
| --- | --- |
| `schema_version` | String `"1.0"` |
| `device` | Nonempty device description, or empty only with unavailable provenance |
| `benchmark` | `"memory_copy"` |
| `unit` | `"GB/s"` |
| `samples` | Array of numbers or explicit `null` values |
| `validated` | Boolean producer correctness outcome |
| `provenance` | `"measured"`, `"synthetic"`, `"predicted"`, or `"unavailable"` |

The native producer can also supply these optional fields:

| Field | Meaning |
| --- | --- |
| `execution_status` | Producer status `"completed"`, `"error"`, or `"unsupported"` |
| `errors` | Array of producer diagnostic strings |
| `run_id` | Nonempty producer run identifier, preferred over the source filename |

Producer status and diagnostics propagate to the report. Errors prevent a pass even when
`execution_status` claims completion. A sidecar can supply a missing execution status but
cannot override producer status; a conflict is rejected as invalid input. Unknown producer
statuses, malformed error arrays, and invalid run IDs are rejected.

Unknown fields, including timestamps, build metadata, rate definitions, and `native_details`,
remain in the retained record but do not change analysis semantics. No protocol or execution
state is inferred from `native_details`.
Unknown versions, other benchmarks, and other units require a coordinated adapter update.
GB/s is retained as reported. The adapter does not infer whether the samples describe payload
rate or effective read-plus-write bandwidth, and it does not infer physical DRAM traffic.

The base example lacks execution status, run IDs, timestamps, measured interval, workload
dimensions, and protocol information. Optional native fields provide some of that metadata;
the consumer still requires explicit comparison context. The source filename supplies the CLI
run ID when the producer omits it. Execution defaults to `unknown` when neither producer nor
context supplies it; `validated=true` never implies successful completion.
The consumer does not establish hardware identity or independently verify the producer's
correctness claim. A full authoritative shared schema and richer producer metadata still
require coordination.

Native no-device failures can report an empty device, `provenance="unavailable"`, empty samples,
and `validated=false`. The adapter retains the unavailable origin and uses the class
`"unavailable device"` rather than inventing a hardware identity. Explicit producer
`execution_status="unsupported"` yields unsupported acceptance and retains its original
diagnostic. Other unavailable records are inconclusive. If unavailable provenance has no
producer execution status, the adapter keeps execution unknown even if caller context asserts
unsupported status. Unavailable provenance can never pass, including inconsistent records
that claim completed execution, successful validation, and positive samples.

## External context

Each input can have its own JSON sidecar. Context contains these fields:

| Field | Meaning |
| --- | --- |
| `workload` | Nonempty object containing the workload parameters |
| `protocol` | Nonempty object containing the experiment protocol |
| `bandwidth_definition` | `"payload"` or `"effective_read_write"` |
| `execution` | Optional `"completed"`, `"error"`, `"timeout"`, `"unsupported"`, or `"unknown"` |

Context is a caller-supplied claim, not observed provenance. The report identifies it as
unverified. The complete sidecar is retained as `Evidence.context_json`.
Without a producer execution status or an explicit context status, execution remains `unknown`.
Producer status takes precedence, and conflicting context status is rejected.
Device, benchmark, unit, and the complete context except execution form the comparison key.
Both runs must have the same key. Unknown extra context fields participate in the key so
that a difference never silently disappears. This conservative equality check can reject
semantically equivalent descriptions. It does not verify that asserted protocols were followed.

The deterministic example context in `tests/analysis/fixtures/synthetic-context.json` is a
simulation. It describes no experiment on the named GPU.

## Statistics and missing data

The internal `Measurement` model supports strictly positive timing and rate samples.
A `Sample` retains its raw value, status, and reason. Null values are missing. Booleans,
nonpositive numbers, strings, and non-finite numbers are invalid. A sample explicitly marked
invalid remains invalid even if its numeric value is positive. The producer adapter marks
all samples invalid when correctness validation fails, while retaining their original values.

`summary = summarize(measurement)` returns total, valid, missing, and invalid counts;
median, mean, minimum, maximum, sample standard deviation; and an exclusion reason for each
missing or invalid sample. These are derived metrics over valid observations only.
The median of an even sample count is the arithmetic mean of the middle pair. Standard
deviation uses the sample formula with divisor `n - 1`. A single valid sample has no sample
standard deviation. An empty or entirely invalid measurement has unavailable statistics,
represented by `None`, rather than zero. No samples are excluded for being slow, and no
percentile, confidence, or tail claim is made.

Missing telemetry stays missing. Policy can require telemetry explicitly. The generic model
records a telemetry description and retains the source record; a telemetry-specific adapter
must validate counters, timestamps, coverage, and collection overhead before those can support
a physical acceptance policy.

## Regression policy

`policy_from_record(record)` accepts this local policy structure:

```json
{
  "version": "example-policy-v1",
  "source": "Explicit criterion agreed for this comparison",
  "applicable_class": "NVIDIA GTX 1660 Ti",
  "criteria": [
    {"metric": "memory_copy.bandwidth", "unit": "GB/s", "operator": ">=", "max_regression": 0.1}
  ],
  "minimum_samples": 3,
  "require_telemetry": false
}
```

Every criterion is required. Policy version, source, applicable class, metric, unit,
comparison operator, and relative tolerance are explicit. `minimum_samples` defaults to three
and must be at least two. `max_regression` is a finite fraction in `[0, 1)`.
`require_telemetry` defaults to false.

`evaluate(candidate, baseline=None, policy=None)` returns a `Report` with acceptance
`pass`, `fail`, `inconclusive`, or `unsupported`. Execution and acceptance are separate.
No baseline or no explicit policy yields inconclusive. Failed correctness, execution errors,
timeouts, unknown execution, mismatched classes, different origins, missing context, missing
required metrics, too few samples, or any missing/invalid sample prevents a pass.
Predicted or unavailable quantities cannot establish acceptance. Synthetic pairs can exercise
policy logic; the report labels their decisions as a synthetic simulation and never as physical
evidence.

Units must match exactly. No implicit unit conversion or payload/effective-bandwidth conversion
occurs. A generic decoder can explicitly normalize units before constructing a `Measurement`,
but it must retain the original source evidence and establish matching semantics.

For a higher-is-better metric, `>=` requires candidate median at least baseline median times
`1 - max_regression`. For lower-is-better metrics, `<=` allows at most baseline median times
`1 + max_regression`. Equality at the boundary is accepted. Direction must agree with the
operator. Relative change is `candidate_median / baseline_median - 1`.

The evaluator also checks the envelope across observed min/max values. For `>=`, pass requires
`candidate_min / baseline_max >= 1 - max_regression`; fail requires
`candidate_max / baseline_min < 1 - max_regression`. For `<=`, pass requires
`candidate_max / baseline_min <= 1 + max_regression`; fail requires
`candidate_min / baseline_max > 1 + max_regression`. All other envelopes are inconclusive.
If any required criterion is inconclusive, the overall result is inconclusive. Otherwise any
failed criterion gives fail; all criteria must pass for an overall pass.

This deliberately conservative observed-range method does not estimate statistical
significance, uncertainty bounds, thermal stability, or future performance. Exact rational
arithmetic on decimal representations decides acceptance without threshold rounding. Derived
ratio and threshold display values use Decimal arithmetic. A physical
acceptance policy still needs an adequate measurement protocol and sample budget.

## Generic integration API

Other producer contracts use `ingest(record, schema, decode)`. The caller supplies a JSON
Schema with an explicit supported dialect and a decoder that returns `Run` containing
`Measurement` and `Sample` values. Validation finishes before the decoder runs.
Domain constructors validate their states. Descriptive statistics and policy evaluation
operate on these types independently of JSON Schema or hardware.

`load_json(path)` rejects malformed JSON, duplicate object keys, non-finite values, and I/O
errors with `RecordError`, including runtime recursion limits for excessively nested JSON.
In-memory records also require actual JSON types and string object keys. `ingest` checks schema validity and validates records with the installed `jsonschema`
implementation, including format checks. Errors include a JSON Pointer to the invalid field.
Only local fragment references are supported; external references are rejected before
validation, and the resolver denies external retrieval. Unknown dialects and unresolved
references fail closed. Neither schemas nor records cause network access.

`Evidence.record_json` and `Evidence.schema_json` preserve canonical JSON for the input and
its consumer validation schema. The SHA-256 `artifact_id` identifies the canonical raw record
only, not an interpretation, external context, policy, or producer revision. Keep the original
record, schema, sidecar, policy, and analysis source revision together when storing a report.
Reports quote untrusted strings so embedded control characters cannot add forged report lines.

## Replay command

From the repository root, summary-only replay is:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m analysis tests/analysis/fixtures/memory-copy-synthetic.json
```

The output labels the record synthetic, reports a median of `242.1 GB/s`, and returns
inconclusive because acceptance evidence is missing. Its exit code is `3`.

A full deterministic simulation is:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m analysis \
  tests/analysis/fixtures/memory-copy-synthetic.json \
  --baseline tests/analysis/fixtures/memory-copy-baseline-synthetic.json \
  --policy tests/analysis/fixtures/synthetic-policy.json \
  --candidate-context tests/analysis/fixtures/synthetic-context.json \
  --baseline-context tests/analysis/fixtures/synthetic-context.json
```

The simulated baseline has three `250 GB/s` samples; the candidate has the exact supplied
three synthetic samples. The explicit ten-percent demonstration policy gives a threshold of
`225 GB/s`, and the synthetic decision is pass. This command returns `0` and makes no hardware
performance claim. Redirect stdout to save a report. Replaying a file never launches a
benchmark.

CLI exit codes are `0` for policy pass, `1` for policy fail, `2` for invalid input or arguments,
`3` for inconclusive evidence, and `4` for unsupported capability. Error details go to stderr.
A nonzero acceptance status does not imply that parsing or execution failed.

## Verification

The complete CPU test command is:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/analysis -v
```

All checked-in records and context/policy fixtures are deterministic and explicitly synthetic.
The native-envelope fixtures are hand-written simulations. The no-device fixture retains
`provenance="unavailable"` and has `fixture_kind="synthetic"`; it contains no measured samples.
No GPU throughput, physical hardware identity, or physical acceptance claim is verified by
these tests. The smallest physical follow-up is to collect valid producer records and matched
protocol metadata from an authorized bounded memory-copy run, then replay them against an
explicit agreed policy. This component provides no benchmark launcher.
