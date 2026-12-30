"""Command line: python -m rag_diagnose report traces.jsonl, or ask "a question"."""

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from rag_diagnose.errors import DiagnosisError
from rag_diagnose.report import LIMIT_NOTE, card, render
from rag_diagnose.rules import diagnose
from rag_diagnose.trace import append_trace, clean_id, load_traces


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number of 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_diagnose", description="Find out why a RAG answer went wrong."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="diagnose the traces in a file (no key needed)")
    report.add_argument("traces", type=Path, help="a file with one JSON trace per line")

    ask = sub.add_parser("ask", help="ask the sample shop a question and diagnose the answer")
    ask.add_argument("question")
    known = ask.add_mutually_exclusive_group()
    known.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="ID",
        help="the passage a right answer needs, for example returns#2. Repeat for more",
    )
    known.add_argument(
        "--unanswerable", action="store_true", help="the sample documents do not answer this"
    )
    ask.add_argument(
        "--context-k", type=_positive, default=3, help="passages shown to the model (default 3)"
    )
    ask.add_argument("--save", type=Path, help="append the trace to this file")
    return parser


def _report(args: argparse.Namespace) -> None:
    print(render(load_traces(args.traces)))


def _ask(args: argparse.Namespace) -> None:
    question = args.question.strip()
    if not question:
        raise DiagnosisError("the question is empty")
    try:
        from rag_diagnose import embeddings, rag
        from rag_diagnose.config import Settings
        from rag_diagnose.providers import build_chat_model
        from rag_diagnose.shop import PASSAGES
    except ImportError as error:
        raise DiagnosisError(
            f'ask needs more packages ({error.name} is missing). Run: pip install -e ".[demo]"'
        ) from None

    try:
        expected = [clean_id(e) for e in args.expect]
    except ValueError as error:
        raise DiagnosisError(f"--expect: {error}") from None
    unknown = [e for e in expected if e not in PASSAGES]
    if unknown:
        raise DiagnosisError(
            f"--expect {', '.join(unknown)}: no such passage. The ids are {', '.join(PASSAGES)}"
        )
    try:
        settings = Settings()
    except ValueError:  # pydantic's text would repeat the value, which may be a secret
        raise DiagnosisError("a value in .env or the environment has the wrong type") from None
    # The model first: a missing key should stop us before the embedding model downloads.
    model = build_chat_model(settings)
    try:
        embedder = embeddings.build_embedder()
    except ImportError:
        raise DiagnosisError('fastembed is missing. Run: pip install -e ".[demo]"') from None
    except Exception as error:
        raise DiagnosisError(
            f"the embedding model could not be loaded ({type(error).__name__}). "
            "The first run needs a network connection."
        ) from None

    answerable = False if args.unanswerable else (True if expected else None)
    trace = asyncio.run(
        rag.ask_and_record(
            question,
            model,
            embedder,
            context_k=args.context_k,
            timeout_seconds=settings.model_timeout_seconds,
            answerable=answerable,
            expected_sources=expected,
            trace_id=f"ask-{uuid.uuid4().hex[:8]}",
        )
    )
    print(card(trace, diagnose(trace)))
    print(f"\n{LIMIT_NOTE}")
    if args.save:
        append_trace(args.save, trace)


def main(argv: list[str] | None = None) -> int:
    # A console that cannot print a character must not end in a stack trace.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    # argparse exits with code 2 on a usage error, the same code as other bad input.
    args = build_parser().parse_args(argv)
    try:
        (_report if args.command == "report" else _ask)(args)
    except DiagnosisError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
