import pytest
from langchain_core.exceptions import OutputParserException

from rag_diagnose import embeddings, load_traces, rag
from rag_diagnose.__main__ import main
from tests.fakes import FakeModel, WordEmbedder

QUESTION = "How long can I return an item?"
ANSWER = rag.Answer(text="30 days.", cited=["returns#2"], abstained=False)


@pytest.fixture
def model(monkeypatch, tmp_path):
    fake = FakeModel(ANSWER)
    monkeypatch.chdir(tmp_path)  # no .env from the real folder
    monkeypatch.setattr("rag_diagnose.providers.build_chat_model", lambda settings: fake)
    monkeypatch.setattr(embeddings, "build_embedder", WordEmbedder)
    return fake


def test_ask_prints_the_answer_and_the_diagnosis(model, capsys):
    assert main(["ask", QUESTION, "--expect", "returns#2"]) == 0
    out = capsys.readouterr().out
    assert "needs_grounding_review" in out and "30 days." in out
    assert "[returns#2]" in model.prompt


def test_context_k_1_changes_the_result_to_ranked_out(model, capsys):
    model.reply = rag.Answer(text="Start a return.", cited=["returns#1"], abstained=False)
    assert main(["ask", QUESTION, "--expect", "returns#2", "--context-k", "1"]) == 0
    assert "  ranked_out" in capsys.readouterr().out
    assert "[returns#2]" not in model.prompt


def test_ask_unanswerable(model, capsys):
    model.reply = rag.Answer(text="I do not know.", cited=[""], abstained=True)
    assert main(["ask", "Do you have a shop in Oslo?", "--unanswerable"]) == 0
    assert "  pass" in capsys.readouterr().out


def test_ask_without_a_label_does_not_guess(model, capsys):
    assert main(["ask", QUESTION]) == 0
    assert "cannot_tell" in capsys.readouterr().out


def test_save_appends_one_trace_each_time(model, tmp_path):
    path = tmp_path / "saved.jsonl"
    path.write_text("")
    for _ in range(2):
        assert main(["ask", QUESTION, "--expect", "returns#2", "--save", str(path)]) == 0
    first, second = load_traces(path)
    assert first.id != second.id


@pytest.mark.parametrize(
    "arguments",
    [["ask", "  "], ["ask", QUESTION, "--expect", "returns#9"], ["ask", QUESTION, "--expect", ""]],
)
def test_bad_arguments(model, arguments):
    assert main(arguments) == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (OutputParserException("x"), "MODEL_OUTPUT_INVALID"),
        (TimeoutError(), "MODEL_TIMEOUT"),
        (RuntimeError("secret text from the provider"), "PROVIDER_ERROR"),
    ],
)
def test_a_failed_model_call(model, capsys, error, code):
    model.error = error
    assert main(["ask", QUESTION]) == 2
    printed = capsys.readouterr().err
    assert code in printed and "secret text" not in printed


def test_no_key_is_reported_before_the_embedding_model_loads(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("MODEL_API_KEY", "OPENAI_API_KEY", "MODEL_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embeddings, "build_embedder", lambda: pytest.fail("loaded"))
    assert main(["ask", QUESTION]) == 2
    assert "PROVIDER_KEY_MISSING" in capsys.readouterr().err
