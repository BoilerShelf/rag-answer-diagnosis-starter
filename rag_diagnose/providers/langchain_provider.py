"""LangChain providers by name: openai (installed by default), anthropic, google_genai, groq.

`MODEL_PROVIDER=openai` or `MODEL_PROVIDER=langchain:openai`. The other packages are optional
extras. Any name LangChain's init_chat_model knows works once its package is installed.
"""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from rag_diagnose.config import Settings
from rag_diagnose.errors import AppError
from rag_diagnose.providers.base import Provider, api_key, require_key

EXTRAS = {"anthropic": "anthropic", "google_genai": "google", "groq": "groq"}


class LangChainProvider(Provider):
    def build(self, settings: Settings) -> BaseChatModel:
        key = api_key(settings, self.choice)
        require_key(key, self.choice, os.environ)
        options = {"api_key": key} if key else {}
        try:
            return init_chat_model(settings.model_name, model_provider=self.choice, **options)
        except ImportError as error:
            extra = EXTRAS.get(self.choice)
            hint = (
                f'Run: pip install -e ".[demo,{extra}]"'
                if extra
                else f"Install the LangChain package for {self.choice}."
            )
            raise AppError(
                "PROVIDER_PACKAGE_MISSING",
                f"The package for {self.choice} is not installed. {hint}",
                status_code=400,
            ) from error
        except ValueError as error:
            raise AppError(
                "PROVIDER_UNKNOWN",
                f"MODEL_PROVIDER={settings.model_provider} is not a LangChain provider name.",
                status_code=400,
            ) from error
