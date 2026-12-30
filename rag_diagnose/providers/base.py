"""What every provider is: a name, and a way to build a LangChain chat model from settings.

The ask command only knows LangChain's chat model interface. A provider's job is to
hand it one, whatever library the model really comes from.
"""

from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel

from rag_diagnose.config import Settings
from rag_diagnose.errors import AppError

# Provider name -> the variable that provider's own library reads for its key.
KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}


class Provider(ABC):
    """One way of getting a model. `choice` is the part of MODEL_PROVIDER after the colon."""

    def __init__(self, choice: str) -> None:
        self.choice = choice

    @abstractmethod
    def build(self, settings: Settings) -> BaseChatModel:
        """Return a chat model. Raise AppError (400) for a setup problem the user can fix."""


def api_key(settings: Settings, choice: str) -> str:
    """MODEL_API_KEY, or the provider's own variable. Empty if neither is set."""
    key = settings.model_api_key.get_secret_value()
    variable = KEY_VARIABLES.get(choice)
    if not key and variable:
        key = getattr(settings, variable.lower()).get_secret_value()
    return key


def require_key(key: str, choice: str, environ: dict[str, str]) -> None:
    """Raise PROVIDER_KEY_MISSING, naming the variable, when a known provider has no key."""
    variable = KEY_VARIABLES.get(choice)
    if variable and not key and not environ.get(variable):
        raise AppError(
            "PROVIDER_KEY_MISSING",
            f"No API key for {choice}. Set MODEL_API_KEY or {variable} in .env.",
            status_code=400,
        )
