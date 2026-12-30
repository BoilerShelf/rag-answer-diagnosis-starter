"""Find out why one RAG answer went wrong."""

from rag_diagnose.errors import DiagnosisError
from rag_diagnose.recorder import TraceRecorder
from rag_diagnose.rules import Diagnosis, diagnose
from rag_diagnose.trace import Trace, append_trace, load_traces

__all__ = [
    "Diagnosis",
    "DiagnosisError",
    "Trace",
    "TraceRecorder",
    "append_trace",
    "diagnose",
    "load_traces",
]
