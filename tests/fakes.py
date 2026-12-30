"""A fake embedder and a fake chat model. They live in tests/ only."""

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda


class WordEmbedder(Embeddings):
    """Counts words from a fixed list, so that the search order is predictable."""

    WORDS = ["return", "item", "refund", "delivery", "address", "lamp", "warranty", "shop"]

    def _vector(self, text: str) -> list[float]:
        lower = text.lower()
        return [float(lower.count(word)) for word in self.WORDS] + [0.1]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeModel:
    """Gives the prepared reply, or raises the prepared error. Keeps the prompt it got."""

    def __init__(self, reply=None, error: Exception | None = None) -> None:
        self.reply, self.error, self.prompt = reply, error, ""

    def with_structured_output(self, schema):
        def answer(messages):
            self.prompt = messages[-1].text
            if self.error:
                raise self.error
            return self.reply

        return RunnableLambda(answer)
