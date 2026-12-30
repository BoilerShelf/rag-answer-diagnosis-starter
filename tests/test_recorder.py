import asyncio
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.graph import END, START, StateGraph

from rag_diagnose import DiagnosisError, TraceRecorder, diagnose
from tests.fakes import WordEmbedder


class Fixed(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        return self.documents


class Reranker(BaseRetriever):
    """Wraps another retriever, reverses its results and keeps the first two."""

    inner: BaseRetriever

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        found = self.inner.invoke(query, config={"callbacks": run_manager.get_child()})
        return found[::-1][:2]


def docs(*ids: str) -> list[Document]:
    return [Document(id=i, page_content=i) for i in ids]


def run(retriever, question="q", id_key=None) -> TraceRecorder:
    recorder = TraceRecorder(id_key=id_key)
    retriever.invoke(question, config={"callbacks": [recorder]})
    return recorder


def build(recorder, **changes):
    values = {"question": "q", "cited": [], "abstained": False, "context_k": 2}
    return recorder.trace(**(values | changes))


def test_ids_stay_in_order():
    trace = build(run(Fixed(documents=docs("c", "a", "b"))))
    assert trace.retrieved == ["c", "a", "b"]
    assert (trace.context_k, trace.shown) == (2, None)


def test_a_vector_store_retriever_inside_a_chain():
    store = InMemoryVectorStore(WordEmbedder())
    store.add_documents([Document(id="lamp#1", page_content="lamp")])
    chain = store.as_retriever() | RunnableLambda(lambda found: found)
    assert build(run(chain)).retrieved == ["lamp#1"]


def test_two_runs_at_once_stay_separate():
    async def one(name: str):
        recorder = TraceRecorder()
        await Fixed(documents=docs(name)).ainvoke("q", config={"callbacks": [recorder]})
        return build(recorder).retrieved

    async def both():
        return await asyncio.gather(one("a"), one("b"))

    assert asyncio.run(both()) == [["a"], ["b"]]


def test_no_recorded_search_is_an_error_not_a_miss():
    with pytest.raises(DiagnosisError, match="no search was recorded"):
        build(TraceRecorder())


def test_a_search_that_found_nothing_is_a_miss():
    trace = build(run(Fixed(documents=[])), expected_sources=["a"], answerable=True)
    assert diagnose(trace).type == "retrieval_miss"


def test_what_a_reranker_dropped_is_ranked_out_not_missed():
    recorder = run(Reranker(inner=Fixed(documents=docs("a", "b", "c"))))
    trace = build(recorder, expected_sources=["a"], answerable=True)
    assert trace.retrieved == ["a", "b", "c"]
    assert trace.shown == ["c", "b"]
    assert diagnose(trace).type == "ranked_out"


def test_a_wrapper_inside_a_wrapper_counts_the_innermost_search():
    inner = Reranker(inner=Fixed(documents=docs("a", "b", "c")))
    trace = build(run(Reranker(inner=inner)))
    assert trace.retrieved == ["a", "b", "c"]
    assert trace.shown == ["b", "c"]


def two_searches() -> TraceRecorder:
    recorder = TraceRecorder()
    for document in ("a", "b"):
        Fixed(documents=docs(document)).invoke("q", config={"callbacks": [recorder]})
    return recorder


def test_two_different_searches_are_not_merged_silently():
    with pytest.raises(DiagnosisError, match="2 searches"):
        build(two_searches())


def test_the_app_can_say_which_search_fed_the_answer():
    assert build(two_searches(), search=-1).retrieved == ["b"]
    assert two_searches().searches == [["a"], ["b"]]
    with pytest.raises(DiagnosisError, match="search=5"):
        build(two_searches(), search=5)


def test_a_failed_search_is_not_counted():
    def fail(_):
        raise RuntimeError("down")

    class Broken(Fixed):
        def _get_relevant_documents(self, query, *, run_manager):
            fail(query)

    recorder = TraceRecorder()
    chain = Broken(documents=[]).with_fallbacks([Fixed(documents=docs("a"))])
    chain.invoke("q", config={"callbacks": [recorder]})
    assert build(recorder).retrieved == ["a"]


def test_the_recorder_works_through_a_langgraph_graph():
    retriever = Fixed(documents=docs("a"))
    graph = StateGraph(dict)
    graph.add_node("search", lambda state: {"found": retriever.invoke("q")})
    graph.add_edge(START, "search")
    graph.add_edge("search", END)
    recorder = TraceRecorder()
    graph.compile().invoke({}, config={"callbacks": [recorder]})
    assert build(recorder).retrieved == ["a"]


def test_a_document_without_an_id_gives_a_clear_error_and_does_not_break_the_app():
    recorder = run(Fixed(documents=[Document(page_content="no id")]))
    with pytest.raises(DiagnosisError, match="Give every one an id"):
        build(recorder)


def test_the_metadata_id_is_preferred_over_the_store_id():
    document = Document(id="0b6c-random", page_content="x", metadata={"id": "returns#2"})
    assert build(run(Fixed(documents=[document]))).retrieved == ["returns#2"]


def test_id_key_names_another_field_and_never_falls_back():
    documents = [Document(id="x", page_content="x", metadata={"chunk_id": 7})]
    assert build(run(Fixed(documents=documents), id_key="chunk_id")).retrieved == ["7"]
    with pytest.raises(DiagnosisError, match="'row'"):
        build(run(Fixed(documents=documents), id_key="row"))


def test_shown_and_context_k_together_are_refused():
    with pytest.raises(DiagnosisError, match="one of the two"):
        build(run(Fixed(documents=docs("a"))), shown=["a"])


def test_a_reranker_under_ainvoke_is_still_one_search():
    retriever = Reranker(inner=Fixed(documents=docs("a", "b", "c")))
    recorder = TraceRecorder()
    asyncio.run(retriever.ainvoke("q", config={"callbacks": [recorder]}))
    trace = build(recorder)
    assert (trace.retrieved, trace.shown) == (["a", "b", "c"], ["c", "b"])


def test_the_id_given_to_the_model_is_the_id_in_the_trace():
    """A store's own id and metadata["id"] can differ. The prompt must use the recorded one."""
    document = Document(id="0b6c-random", page_content="x", metadata={"id": "returns#2"})
    recorder = run(Fixed(documents=[document]))
    cited = [recorder.id_of(document)]
    trace = build(recorder, cited=cited, expected_sources=["returns#2"], answerable=True)
    assert diagnose(trace).type == "needs_grounding_review"


@pytest.mark.parametrize("field", ["cited", "shown", "expected_sources"])
@pytest.mark.parametrize("value", ["returns#2", 7])
def test_ids_must_be_a_list_and_are_never_split_into_letters(field, value):
    changes = {field: value}
    if field == "shown":
        changes["context_k"] = None
    with pytest.raises(DiagnosisError, match=f"{field} must be a list"):
        build(run(Fixed(documents=docs("returns#2"))), **changes)
