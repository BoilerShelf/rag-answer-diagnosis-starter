"""LlamaIndex providers: `MODEL_PROVIDER=llamaindex:openai`, and the wrapper all LlamaIndex
models use.

llama-index-core is imported only when a message is sent, so the rest of the app does not
need it installed. Install it with: pip install -e ".[demo,llamaindex]"
"""

import importlib
import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from rag_diagnose.config import Settings
from rag_diagnose.errors import AppError
from rag_diagnose.providers.base import Provider, api_key, require_key

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}

# choice -> (module, class). Add a line here to support another LlamaIndex LLM class.
LLAMAINDEX_LLMS = {"openai": ("llama_index.llms.openai", "OpenAI")}


class LlamaIndexChatModel(BaseChatModel):
    """Presents a LlamaIndex LLM as a LangChain chat model that gives structured output."""

    llm: Any

    @property
    def _llm_type(self) -> str:
        return "llamaindex"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("This model gives structured output only.")

    def with_structured_output(
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable[list[BaseMessage], BaseModel]:
        async def reply(messages: list[BaseMessage]) -> BaseModel:
            from llama_index.core.llms import ChatMessage

            converted = [
                ChatMessage(role=_ROLES.get(m.type, "user"), content=m.text) for m in messages
            ]
            response = await self.llm.as_structured_llm(schema).achat(converted)
            return response.raw

        return RunnableLambda(reply)


class LlamaIndexProvider(Provider):
    def build(self, settings: Settings) -> BaseChatModel:
        target = LLAMAINDEX_LLMS.get(self.choice)
        if target is None:
            raise AppError(
                "PROVIDER_UNKNOWN",
                f"MODEL_PROVIDER={settings.model_provider} is not supported. "
                f"Use llamaindex:{' or llamaindex:'.join(LLAMAINDEX_LLMS)}, "
                "or MODEL_PROVIDER=custom.",
                status_code=400,
            )
        key = api_key(settings, self.choice)
        require_key(key, self.choice, os.environ)
        try:
            module_name, class_name = target
            llm_class = getattr(importlib.import_module(module_name), class_name)
        except ImportError as error:
            raise AppError(
                "PROVIDER_PACKAGE_MISSING",
                'LlamaIndex is not installed. Run: pip install -e ".[demo,llamaindex]"',
                status_code=400,
            ) from error
        options = {"api_key": key} if key else {}
        return LlamaIndexChatModel(llm=llm_class(model=settings.model_name, **options))
