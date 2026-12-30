"""The fixed rules. The checks run in this order and the first match is the type.

The type names and the order follow the guide "Why Did the RAG Chatbot Get It Wrong?".
The `also` lines name other problems that the first match would otherwise hide.
"""

from dataclasses import dataclass

from rag_diagnose.trace import Trace

LOOK_AT = {
    "pass": "",
    "answered_unanswerable": "The instruction to decline.",
    "citation_not_in_context": "Citation checking.",
    "retrieval_miss": (
        "Splitting, indexing, search. First check that the expected id exists in your index."
    ),
    "ranked_out": "Ranking, or how many passages you pass to the model.",
    "refused_with_evidence": "The answering instructions.",
    "evidence_ignored": "Read the answer yourself.",
    "needs_grounding_review": "Compare the answer with the source.",
    "cannot_tell": (
        "Add expected_sources to the trace, or set answerable to false, then run report again."
    ),
}


@dataclass(frozen=True)
class Diagnosis:
    type: str  # a key of LOOK_AT; cannot_tell means the trace lacks what a person knows
    happened: str
    also: tuple[str, ...] = ()

    @property
    def look_at(self) -> str:
        return LOOK_AT[self.type]

    @property
    def clean(self) -> bool:
        """Nothing left to look at."""
        return self.type == "pass" and not self.also


def _names(ids: list[str]) -> str:
    return ", ".join(dict.fromkeys(ids))


def diagnose(trace: Trace) -> Diagnosis:
    shown = set(trace.in_context)
    invented = [c for c in trace.cited if c not in shown]
    invented_line = f"It cites {_names(invented)}, which the model was not shown."

    if trace.answerable is False:
        also = (invented_line,) if invented else ()
        if trace.abstained:
            return Diagnosis("pass", "Declined a question the documents do not answer.", also)
        return Diagnosis(
            "answered_unanswerable",
            "Answered, although the documents do not cover the question.",
            also,
        )

    expected = list(dict.fromkeys(trace.expected_sources))
    if not expected:
        if invented:
            return Diagnosis("citation_not_in_context", invented_line)
        return Diagnosis(
            "cannot_tell",
            "The trace does not say which source was right, so search and ranking "
            "cannot be judged.",
        )

    # A passage the model saw counts as found, even if the search list lacks it.
    found = set(trace.retrieved) | shown
    not_found = [e for e in expected if e not in found]
    cut = [e for e in expected if e in found and e not in shown]
    any_found = len(not_found) < len(expected)
    any_shown = any(e in shown for e in expected)

    def missing_lines() -> list[str]:
        lines = []
        if not_found:
            lines.append(f"The search did not find {_names(not_found)}.")
        if cut:
            lines.append(f"Found but not shown to the model: {_names(cut)}.")
        return lines

    declined_rightly = (
        ("It declined, which was right for what it was shown. The problem is earlier.",)
        if trace.abstained
        else ("It answered without the expected source.",)
    )

    if invented:
        return Diagnosis("citation_not_in_context", invented_line, tuple(missing_lines()))
    if not any_found:
        return Diagnosis(
            "retrieval_miss", f"The search did not find {_names(expected)}.", declined_rightly
        )
    if not any_shown:
        also = [f"The search did not find {_names(not_found)}."] if not_found else []
        return Diagnosis("ranked_out", _ranked_out(trace, cut), (*also, *declined_rightly))
    if trace.abstained:
        also = missing_lines()
        if also:
            also.append("Not every expected source was shown, so declining may have been right.")
        return Diagnosis(
            "refused_with_evidence",
            "The model was shown an expected source, but declined.",
            tuple(also),
        )
    if not any(e in shown and e in trace.cited for e in expected):
        happened = "An expected source was shown, but the answer does not cite it."
        if not trace.cited:
            happened = "The answer cites nothing."
        return Diagnosis("evidence_ignored", happened, tuple(missing_lines()))
    happened = " ".join(["An expected source was shown and cited.", *missing_lines()])
    return Diagnosis("needs_grounding_review", happened)


def _ranked_out(trace: Trace, cut: list[str]) -> str:
    # A rank only means something when the model was shown the top of one list.
    if trace.context_k is None:
        return f"The search found {_names(cut)}, but it was not among the passages shown."
    rank = min(trace.retrieved.index(e) + 1 for e in cut)
    return f"Found at rank {rank}, but the model was shown only the top {trace.context_k}."
