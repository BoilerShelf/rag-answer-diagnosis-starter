"""One trace: what one RAG run was asked, found, was shown and cited.

A trace is one JSON object on one line. A wrong type or a misspelt key is an error,
because a value that is quietly ignored would give a wrong diagnosis.
"""

from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag_diagnose.errors import DiagnosisError


def clean_id(value: str) -> str:
    """Models often write [returns#2] for the id returns#2."""
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()
    if not value:
        raise ValueError("an id must not be empty")
    return value


Id = Annotated[str, AfterValidator(clean_id)]


class Trace(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)

    # What a person knows. A trace fresh from an app has neither.
    answerable: bool | None = None
    expected_sources: list[Id] = []

    # What the system did.
    retrieved: list[Id]  # found by the search, best first
    context_k: int | None = Field(default=None, ge=1)  # the model saw the first k of these
    shown: list[Id] | None = None  # or exactly these, after reranking or trimming
    cited: list[Id]
    abstained: bool
    answer: str | None = None

    # Yours to use, for example the model and prompt version. Not read by the rules.
    meta: dict[str, Any] = {}
    expected_result: str | None = None  # only in the sample file

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.context_k is None) == (self.shown is None):
            raise ValueError("give context_k or shown, one of the two")
        if self.answerable is False and self.expected_sources:
            raise ValueError("answerable is false, so expected_sources must be empty")
        return self

    @property
    def in_context(self) -> list[str]:
        """The passages the model saw."""
        return self.shown if self.shown is not None else self.retrieved[: self.context_k]

    def to_line(self) -> str:
        return self.model_dump_json(exclude_defaults=True)


def describe_problem(error: ValidationError) -> str:
    """Field names and reasons only. The values can be private text."""
    parts = []
    for item in error.errors():
        field = ".".join(str(p) for p in item["loc"])
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(parts)


def load_traces(path: str | Path) -> list[Trace]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise DiagnosisError(f"{path} is not a UTF-8 text file") from None
    except OSError as error:
        raise DiagnosisError(f"cannot read {path}: {error.strerror or error}") from None
    traces = []
    # Not splitlines(): a JSON string may hold characters that it treats as line breaks.
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            traces.append(Trace.model_validate_json(line))
        except ValidationError as error:
            raise DiagnosisError(f"{path} line {number}: {describe_problem(error)}") from None
    if not traces:
        raise DiagnosisError(f"{path} holds no traces")
    return traces


def append_trace(path: str | Path, trace: Trace) -> None:
    path = Path(path)
    try:
        with path.open("a+b") as file:
            # Do not glue the new line onto a last line that has no line break.
            if file.tell():
                file.seek(-1, 2)
                if file.read(1) != b"\n":
                    file.write(b"\n")
            file.write(trace.to_line().encode("utf-8") + b"\n")
    except OSError as error:
        raise DiagnosisError(f"cannot write {path}: {error.strerror or error}") from None
