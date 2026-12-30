"""A LangChain callback that records what your retriever returned.

Use one recorder for one question:

    recorder = TraceRecorder()
    reply = chain.invoke(question, config={"callbacks": [recorder]})
    trace = recorder.trace(question=question, context_k=3, cited=[...], abstained=False)

The recorder never raises while your app runs. A problem is reported by `trace()`.
"""

import uuid
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from pydantic import ValidationError

from rag_diagnose.errors import DiagnosisError
from rag_diagnose.trace import Trace, describe_problem


def _id_list(name: str, ids: object) -> list:
    # list("returns#2") is nine one-letter ids, which would give a confident wrong diagnosis.
    if isinstance(ids, str | bytes) or not isinstance(ids, Iterable):
        raise DiagnosisError(f'{name} must be a list of ids, for example {name}=["returns#2"]')
    return list(ids)


class TraceRecorder(BaseCallbackHandler):
    # Run in the caller's own thread, so that events arrive in order.
    run_inline = True

    def __init__(self, id_key: str | None = None) -> None:
        """`id_key` names the metadata field that holds the id, for example "chunk_id".

        Without it the id is metadata["id"], or else the document's own id.
        """
        self.id_key = id_key
        self._parents: dict[UUID, UUID | None] = {}
        self._retrievers: list[UUID] = []
        self._results: dict[UUID, list[str | None]] = {}

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs: Any):
        self._parents[run_id] = parent_run_id

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs: Any):
        self._parents[run_id] = parent_run_id

    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kwargs: Any):
        self._parents[run_id] = parent_run_id
        self._retrievers.append(run_id)

    def on_retriever_end(self, documents: Sequence[Document], *, run_id: UUID, **kwargs: Any):
        if run_id not in self._retrievers:  # started before this recorder was listening
            self._retrievers.append(run_id)
            self._parents.setdefault(run_id, kwargs.get("parent_run_id"))
        self._results[run_id] = [self.id_of(document) for document in documents]

    def id_of(self, document: Document) -> str | None:
        """The id this recorder notes for a document. Show the model the same one."""
        if self.id_key:
            value = document.metadata.get(self.id_key)
        else:
            value = document.metadata.get("id")
            if value is None:
                value = document.id
        if isinstance(value, bool) or not isinstance(value, str | int | UUID):
            return None
        return str(value).strip() or None

    def _retriever_above(self, run_id: UUID) -> UUID | None:
        """The outermost retriever this run sits inside, if any."""
        outer = None
        parent = self._parents.get(run_id)
        while parent is not None:
            if parent in self._retrievers:
                outer = parent
            parent = self._parents.get(parent)
        return outer

    def _searches(self) -> list[tuple[list[str | None], list[str | None]]]:
        """(found, returned) for every search your app made.

        A retriever that wraps another one, such as a reranker, is one search: the inner
        retrievers say what was found, the outer one says what was returned.
        """
        inner: dict[UUID, list[UUID]] = {}
        outer = []
        for run_id in self._retrievers:
            above = self._retriever_above(run_id)
            if above is None:
                outer.append(run_id)
            else:
                inner.setdefault(above, []).append(run_id)
        searches = []
        for run_id in outer:
            returned = self._results.get(run_id)
            if returned is None:  # it failed
                continue
            found = returned
            below = [i for i in inner.get(run_id, []) if i in self._results]
            # Only the innermost ones did the searching.
            parents = {a for i in below for a in self._ancestors(i)}
            leaves = [i for i in below if i not in parents]
            if leaves:
                merged = [d for i in leaves for d in self._results[i]]
                found = list(dict.fromkeys([*merged, *returned]))
            searches.append((found, returned))
        return searches

    def _ancestors(self, run_id: UUID) -> Iterable[UUID]:
        parent = self._parents.get(run_id)
        while parent is not None:
            yield parent
            parent = self._parents.get(parent)

    @property
    def searches(self) -> list[list[str | None]]:
        """The ids each search returned, in the order the searches started."""
        return [returned for _, returned in self._searches()]

    def _one_search(self, choice: int | None) -> tuple[list[str], list[str]]:
        searches = self._searches()
        if not searches:
            raise DiagnosisError(
                "no search was recorded. The recorder only sees a LangChain retriever, so "
                "use vector_store.as_retriever() rather than similarity_search(), and pass "
                'config={"callbacks": [recorder]} to the call that searches.'
            )
        if choice is None:
            if any(s != searches[0] for s in searches[1:]):
                raise DiagnosisError(
                    f"{len(searches)} searches with different results were recorded. Say "
                    "which one fed the answer with search=0, search=1 or search=-1 for the "
                    "last, or use one recorder for each question."
                )
            choice = 0
        try:
            found, returned = searches[choice]
        except IndexError:
            raise DiagnosisError(
                f"search={choice}, but {len(searches)} searches were recorded"
            ) from None
        if None in found or None in returned:
            where = f"metadata[{self.id_key!r}]" if self.id_key else 'an id or metadata["id"]'
            raise DiagnosisError(f"a retrieved document has no {where}. Give every one an id.")
        return found, returned

    def trace(
        self,
        *,
        question: str,
        cited: Iterable[str],
        abstained: bool,
        context_k: int | None = None,
        shown: Iterable[str] | None = None,
        answer: str | None = None,
        answerable: bool | None = None,
        expected_sources: Iterable[str] = (),
        id: str | None = None,
        search: int | None = None,
    ) -> Trace:
        """Build the trace. Give `context_k` if the model saw the first k results of the
        retriever, or `shown` with the exact ids if your app reordered, dropped or trimmed any.
        """
        if (context_k is None) == (shown is None):
            raise DiagnosisError("give context_k or shown, one of the two")
        found, returned = self._one_search(search)
        if shown is None and found != returned:
            # Something reranked or filtered after the search: name the passages.
            if context_k is not None and context_k < 1:
                raise DiagnosisError("context_k must be 1 or more")
            shown, context_k = returned[:context_k], None
        try:
            return Trace(
                id=id or uuid.uuid4().hex[:8],
                question=question,
                answerable=answerable,
                expected_sources=_id_list("expected_sources", expected_sources),
                retrieved=found,
                context_k=context_k,
                shown=None if shown is None else _id_list("shown", shown),
                cited=_id_list("cited", cited),
                abstained=abstained,
                answer=answer,
            )
        except ValidationError as error:
            raise DiagnosisError(describe_problem(error)) from None
