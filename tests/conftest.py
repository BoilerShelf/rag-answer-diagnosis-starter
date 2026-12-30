from rag_diagnose.trace import Trace


def make_trace(**changes) -> Trace:
    """One right answer; each test changes what it is about."""
    values = {
        "id": "T1",
        "question": "How long is the warranty?",
        "answerable": True,
        "expected_sources": ["warranty#1"],
        "retrieved": ["warranty#1", "care#1", "care#2"],
        "context_k": 2,
        "cited": ["warranty#1"],
        "abstained": False,
    }
    values.update(changes)
    if values.get("shown") is not None and "context_k" not in changes:
        values["context_k"] = None
    return Trace.model_validate(values)
