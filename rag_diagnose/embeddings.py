"""The embedder of `ask`: BAAI/bge-small-en-v1.5, run on your machine.

It needs no API key. The first run downloads the model (about 67 MB) and keeps it in a
cache. The tests use a fake embedder that lives in tests/ only.
"""

from langchain_core.embeddings import Embeddings


class BgeEmbedder(Embeddings):
    MODEL = "BAAI/bge-small-en-v1.5"

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(self.MODEL)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [v.tolist() for v in self._model.query_embed(text)][0]


def build_embedder() -> Embeddings:
    return BgeEmbedder()
