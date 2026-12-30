from pathlib import Path

import pytest

from rag_diagnose import diagnose, load_traces
from tests.conftest import make_trace

SAMPLES = load_traces(Path(__file__).parent.parent / "examples" / "traces.jsonl")


@pytest.mark.parametrize("trace", SAMPLES, ids=lambda t: t.id)
def test_each_sample(trace):
    assert diagnose(trace).type == trace.expected_result


def test_samples_cover_every_type():
    assert len({t.expected_result for t in SAMPLES}) == 8


def test_an_answer_that_cites_nothing():
    result = diagnose(make_trace(cited=[]))
    assert (result.type, result.happened) == ("evidence_ignored", "The answer cites nothing.")


def test_one_of_two_sources_not_found():
    result = diagnose(make_trace(expected_sources=["warranty#1", "parts#3"]))
    assert result.type == "needs_grounding_review"
    assert "did not find parts#3" in result.happened


def test_one_of_two_sources_cut_off():
    result = diagnose(make_trace(expected_sources=["warranty#1", "care#2"]))
    assert result.type == "needs_grounding_review"
    assert "not shown to the model: care#2" in result.happened


def test_a_refusal_with_half_the_evidence_is_not_only_blamed_on_the_instructions():
    trace = make_trace(expected_sources=["warranty#1", "care#2"], cited=[], abstained=True)
    result = diagnose(trace)
    assert result.type == "refused_with_evidence"
    assert any("may have been right" in line for line in result.also)


def test_an_invented_citation_wins_over_a_retrieval_miss_and_the_miss_is_still_named():
    result = diagnose(make_trace(retrieved=["care#1"], cited=["ghost#1"]))
    assert result.type == "citation_not_in_context"
    assert result.also == ("The search did not find warranty#1.",)


@pytest.mark.parametrize(
    ("abstained", "expected"), [(True, "pass"), (False, "answered_unanswerable")]
)
def test_unanswerable_is_decided_first(abstained, expected):
    trace = make_trace(
        answerable=False, expected_sources=[], cited=["ghost#1"], abstained=abstained
    )
    result = diagnose(trace)
    assert result.type == expected
    assert "ghost#1" in result.also[0]
    assert not result.clean


@pytest.mark.parametrize("answerable", [None, True])
def test_without_the_right_source_nothing_is_guessed(answerable):
    assert diagnose(make_trace(answerable=answerable, expected_sources=[])).type == "cannot_tell"


def test_an_invented_citation_is_reported_even_without_labels():
    trace = make_trace(answerable=None, expected_sources=[], cited=["ghost#1"])
    assert diagnose(trace).type == "citation_not_in_context"


def test_brackets_around_a_cited_id_are_not_an_invented_citation():
    assert diagnose(make_trace(cited=["[warranty#1]"])).type == "needs_grounding_review"


@pytest.mark.parametrize("abstained", [True, False])
def test_a_miss_says_whether_declining_was_right(abstained):
    result = diagnose(make_trace(retrieved=["care#1"], cited=[], abstained=abstained))
    assert result.type == "retrieval_miss"
    assert ("declined, which was right" in result.also[0]) is abstained


def test_ranked_out_states_the_rank():
    result = diagnose(make_trace(retrieved=["care#1", "care#2", "warranty#1"], cited=["care#1"]))
    assert result.type == "ranked_out"
    assert result.happened == "Found at rank 3, but the model was shown only the top 2."


def test_a_shown_list_decides_instead_of_the_top_results():
    """The app reordered: the source was first in the search but never reached the model."""
    result = diagnose(make_trace(shown=["care#1", "care#2"], cited=["care#1"]))
    assert result.type == "ranked_out"
    assert "rank" not in result.happened


def test_a_passage_that_was_shown_is_not_a_retrieval_miss():
    trace = make_trace(retrieved=["care#1"], shown=["care#1", "warranty#1"])
    assert diagnose(trace).type == "needs_grounding_review"
