"""Picks a provider from MODEL_PROVIDER and builds the chat model.

    openai, anthropic, google_genai, groq   LangChain by name (also written langchain:openai)
    llamaindex:openai                       a LlamaIndex LLM
    custom                                  your own function, see MODEL_FACTORY

To add a provider family, write a Provider subclass and add it to REGISTRY.
"""

from langchain_core.language_models import BaseChatModel

from rag_diagnose.config import Settings
from rag_diagnose.providers.base import Provider
from rag_diagnose.providers.custom_provider import CustomProvider
from rag_diagnose.providers.langchain_provider import LangChainProvider
from rag_diagnose.providers.llamaindex_provider import LlamaIndexProvider

REGISTRY: dict[str, type[Provider]] = {
    "langchain": LangChainProvider,
    "llamaindex": LlamaIndexProvider,
    "custom": CustomProvider,
}


def get_provider(model_provider: str) -> Provider:
    family, separator, choice = model_provider.partition(":")
    if separator and family in REGISTRY:
        return REGISTRY[family](choice)
    if model_provider == "custom":
        return CustomProvider("")
    return LangChainProvider(model_provider)  # a bare name is a LangChain provider


def build_chat_model(settings: Settings) -> BaseChatModel:
    return get_provider(settings.model_provider).build(settings)
