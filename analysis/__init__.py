"""CPU-only benchmark analysis with caller-owned producer contracts."""

from .adapters import ingest_memory_copy, policy_from_record
from .model import Measurement, RecordError, Run, Sample
from .policy import Criterion, Decision, Policy, Report, evaluate
from .report import render_report
from .statistics import Summary, summarize
from .validation import Evidence, ingest, load_json

__all__ = [
    "Criterion", "Decision", "Evidence", "Measurement", "Policy", "RecordError", "Report",
    "Run", "Sample", "Summary", "evaluate", "ingest", "ingest_memory_copy", "load_json",
    "policy_from_record", "render_report", "summarize",
]
