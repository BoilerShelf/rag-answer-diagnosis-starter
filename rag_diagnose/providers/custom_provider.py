"""Your own model: `MODEL_PROVIDER=custom` and `MODEL_FACTORY=module:function`.

The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM.
Put the module in the folder you run the command from.
"""

import importlib

from langchain_core.language_models import BaseChatModel

from rag_diagnose.config import Settings
from rag_diagnose.errors import AppError
from rag_diagnose.providers.base import Provider
from rag_diagnose.providers.llamaindex_provider import LlamaIndexChatModel


class CustomProvider(Provider):
    def build(self, settings: Settings) -> BaseChatModel:
        path = settings.model_factory
        if not path:
            raise AppError(
                "MODEL_FACTORY_INVALID",
                "MODEL_PROVIDER=custom needs MODEL_FACTORY=module:function.",
                status_code=400,
            )
        module_name, _, function_name = path.partition(":")
        try:
            model = getattr(importlib.import_module(module_name), function_name)()
        except Exception as error:  # the message names the setting, the cause goes to the log
            raise AppError(
                "MODEL_FACTORY_INVALID",
                f"MODEL_FACTORY={path} could not be loaded. Use module:function.",
                status_code=400,
            ) from error
        if isinstance(model, BaseChatModel):
            return model
        if hasattr(model, "as_structured_llm"):
            return LlamaIndexChatModel(llm=model)
        raise AppError(
            "MODEL_FACTORY_INVALID",
            "The function must return a LangChain chat model or a LlamaIndex LLM.",
            status_code=400,
        )
