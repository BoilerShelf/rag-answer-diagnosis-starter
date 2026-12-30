"""The terminal table and one card per answer that needs a look."""

import textwrap

from rag_diagnose.rules import Diagnosis, diagnose
from rag_diagnose.trace import Trace

LIMIT_NOTE = "Types come from fixed rules. Whether an answer matches its source needs a person."
_WIDTH = 100
_QUESTION_WIDTH = 52


def _plain(text: str) -> str:
    """One line, without control characters: trace text comes from outside."""
    return "".join(c for c in " ".join(text.split()) if c.isprintable())


def _short(text: str, width: int) -> str:
    text = _plain(text)
    return text if len(text) <= width else text[: width - 3] + "..."


def _field(label: str, text: str) -> str:
    return textwrap.fill(
        _plain(text) or "-",
        width=_WIDTH,
        initial_indent=f"  {label:<10} ",
        subsequent_indent=" " * 13,
        break_long_words=False,
        break_on_hyphens=False,
    )


def card(trace: Trace, result: Diagnosis) -> str:
    if trace.answerable is False:
        expected = "no source, the documents do not answer this"
    else:
        expected = ", ".join(trace.expected_sources) or "not given"
    lines = [
        f"{_plain(trace.id)}  {result.type}",
        _field("Question", trace.question),
        _field("Expected", expected),
        _field("Found", ", ".join(trace.retrieved) or "nothing"),
        _field("Shown", ", ".join(trace.in_context) or "nothing"),
        _field("Cited", ", ".join(trace.cited) or "nothing"),
    ]
    if trace.answer:
        lines.append(_field("Answer", trace.answer))
    lines.append(_field("Happened", result.happened))
    lines.extend(_field("Also" if i == 0 else "", line) for i, line in enumerate(result.also))
    if result.look_at:
        lines.append(_field("Look at", result.look_at))
    return "\n".join(lines)


def render(traces: list[Trace]) -> str:
    results = [(trace, diagnose(trace)) for trace in traces]
    rows = [(_short(t.id, 24), r.type, _short(t.question, _QUESTION_WIDTH)) for t, r in results]
    headers = ("Id", "Type", "Question")
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def fmt(cells: tuple[str, ...]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip()

    out = [fmt(headers), "  ".join("-" * w for w in widths), *(fmt(row) for row in rows)]
    for trace, result in results:
        if not result.clean:
            out += ["", card(trace, result)]
    return "\n".join([*out, "", LIMIT_NOTE])
