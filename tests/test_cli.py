import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag_diagnose import append_trace, load_traces
from rag_diagnose.__main__ import main
from tests.conftest import make_trace

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "examples" / "traces.jsonl"
GOOD = make_trace().to_line()


def with_changes(**changes) -> str:
    return json.dumps(json.loads(GOOD) | changes)


def test_report_on_the_samples(capsys):
    assert main(["report", str(SAMPLES)]) == 0
    out = capsys.readouterr().out
    assert "D02  ranked_out" in out
    assert "Found at rank 5, but the model was shown only the top 3." in out
    assert out.count("D08") == 1  # in the table only: a clean pass needs no card
    assert out.rstrip().endswith("needs a person.")


def test_report_needs_no_demo_package_and_no_key():
    """Importing the command line and running report must not pull in the demo packages."""
    code = (
        "import sys\n"
        "for name in ('fastembed', 'langchain', 'pydantic_settings', 'openai'):\n"
        "    sys.modules[name] = None\n"
        "from rag_diagnose.__main__ import main\n"
        f"sys.exit(main(['report', {str(SAMPLES)!r}]))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={"PATH": os.environ["PATH"]})
    assert done.returncode == 0


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("not json", "line 2: Invalid JSON"),
        ("[1]", "line 2:"),
        (with_changes(abstained="false"), "abstained"),
        (with_changes(context_k=0), "context_k"),
        (with_changes(context_k="3"), "context_k"),
        (with_changes(shown=["a"]), "one of the two"),
        (with_changes(answerable=False), "expected_sources must be empty"),
        (with_changes(expected_source=["x"]), "expected_source"),
        (with_changes(retrieved=[""]), "must not be empty"),
    ],
)
def test_a_bad_line_gives_its_number_and_exit_code_2(tmp_path, capsys, line, problem):
    path = tmp_path / "traces.jsonl"
    path.write_text(f"{GOOD}\n{line}\n")
    assert main(["report", str(path)]) == 2
    error = capsys.readouterr().err
    assert "line 2" in error and problem in error
    assert "Traceback" not in error


@pytest.mark.parametrize("content", [b"", b"\n\n", b"\xff\xfe\x00"])
def test_an_unreadable_file(tmp_path, content):
    path = tmp_path / "traces.jsonl"
    path.write_bytes(content)
    assert main(["report", str(path)]) == 2


def test_a_missing_file(tmp_path):
    assert main(["report", str(tmp_path / "none.jsonl")]) == 2


def test_a_byte_order_mark_and_unusual_line_breaks_inside_text(tmp_path):
    path = tmp_path / "traces.jsonl"
    text = make_trace(answer="one\u2028two").to_line()
    path.write_text(f"\ufeff{text}\r\n", encoding="utf-8")
    assert load_traces(path)[0].answer == "one\u2028two"


def test_control_characters_do_not_reach_the_terminal(tmp_path, capsys):
    path = tmp_path / "traces.jsonl"
    path.write_text(make_trace(question="red \x1b[31m text", cited=[]).to_line())
    assert main(["report", str(path)]) == 0
    assert "\x1b" not in capsys.readouterr().out


def test_a_plain_string_path_works_and_a_missing_line_break_is_added(tmp_path):
    path = str(tmp_path / "traces.jsonl")
    Path(path).write_text(GOOD)  # no line break at the end
    append_trace(path, make_trace(id="T2"))
    assert [t.id for t in load_traces(path)] == ["T1", "T2"]
