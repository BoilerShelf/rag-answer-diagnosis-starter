# RAG Answer Diagnosis Starter: Find Out Why a RAG Answer Is Wrong

[![CI](https://github.com/BoilerShelf/rag-answer-diagnosis-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/rag-answer-diagnosis-starter/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Debug a wrong RAG answer in Python. Was it the search, the ranking or the model? Record one trace and get the type of failure, the reason and where to look. It is a small command line tool, with a LangChain callback that records the trace, for developers who need to explain one failed answer.

Diagnosing a recorded answer needs no API key. Only the live demo does.

Need the full application? See [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=rag-answer-diagnosis-starter).

## Example: RAG failure report

From `python -m rag_diagnose report examples/traces.jsonl`, shortened to the table, one card and the last line:

```text
Id   Type                     Question
---  -----------------------  -------------------------------------
D01  needs_grounding_review   How long is the warranty on the lamp?
D02  ranked_out               Can I change my delivery address?
D03  answered_unanswerable    Do you have a shop in Oslo?
D04  citation_not_in_context  What do I do if a part is missing?
D05  retrieval_miss           Which bulbs fit the desk lamp?
D06  refused_with_evidence    Can I return a sale item?
D07  evidence_ignored         Is assembly included?
D08  pass                     Who is your electricity supplier?

D02  ranked_out
  Question   Can I change my delivery address?
  Expected   orders#4
  Found      delivery#1, delivery#2, contact#1, delivery#3, orders#4
  Shown      delivery#1, delivery#2, contact#1
  Cited      delivery#1
  Answer     Delivery takes three to five working days.
  Happened   Found at rank 5, but the model was shown only the top 3.
  Also       It answered without the expected source.
  Look at    Ranking, or how many passages you pass to the model.

Types come from fixed rules. Whether an answer matches its source needs a person.
```

## Features

- Seven failure types and a pass, decided by fixed rules. No model is called to judge an answer.
- A reason and a place to look for every result, and an extra line when a second problem hides behind the first.
- `TraceRecorder`, a LangChain callback that notes what your retriever returned. It works in LangGraph too.
- A strict JSON Lines trace format that apps without LangChain can write themselves.
- A live demo, `ask`, that runs a small RAG and diagnoses its answer.

**Stack:** Python 3.12, LangChain, Pydantic, fastembed (for the live demo), LlamaIndex (optional), pytest.

## Quick start: diagnose a RAG answer locally

Needs Python 3.12 or newer. No Docker, no API key.

```bash
git clone https://github.com/BoilerShelf/rag-answer-diagnosis-starter.git
cd rag-answer-diagnosis-starter
pip install -e .
python -m rag_diagnose report examples/traces.jsonl
```

Use a virtual environment if your system asks for one.

## Try it live

On an Intel Mac, `uv sync --extra demo` fails, because the locked `onnxruntime` that the embedding model needs has no build for it. `report` is not affected.

`ask` runs a small LangChain RAG over the passages of an invented shop ([`rag_diagnose/shop.py`](rag_diagnose/shop.py)), records a trace and diagnoses the answer.

```bash
pip install -e ".[demo]"
cp .env.example .env        # then put your key in .env
python -m rag_diagnose ask "How long can I return an item?" --expect returns#2
python -m rag_diagnose ask "How long can I return an item?" --expect returns#2 --context-k 1
```

The first run downloads the local embedding model, about 67 MB. The second command shows the model only the first passage. From a real run with `gemini-3.5-flash-lite`:

```text
ask-2f020cb3  ranked_out
  Question   How long can I return an item?
  Expected   returns#2
  Found      returns#1, returns#2, returns#3, delivery#1, orders#4
  Shown      returns#1
  Cited      returns#1
  Answer     You can return an item as long as it is unused and in its box.
  Happened   Found at rank 2, but the model was shown only the top 1.
  Also       It answered without the expected source.
  Look at    Ranking, or how many passages you pass to the model.
```

The answer sounds reasonable and does not say how long. With the default of three passages, the same question was answered with "30 days" and came out as `needs_grounding_review`. A model can reply differently from one run to the next, so run a question more than once before you trust a change.

| Option | Meaning |
|---|---|
| `--expect ID` | The passage a right answer needs. Repeat it for more than one |
| `--unanswerable` | The passages do not answer this question |
| `--context-k N` | How many passages the model is shown. Default 3 |
| `--save FILE` | Append the trace to a file that `report` can read |

## Record a trace from your own app

This is the part to take with you. `TraceRecorder` is a LangChain callback: it notes what your retriever returned. This script runs as written after `pip install -e ".[demo,google]"`, with `GOOGLE_API_KEY` set in your shell. Put your own retriever and model in place of these.

```python
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel

from rag_diagnose import TraceRecorder, append_trace, diagnose
from rag_diagnose.embeddings import BgeEmbedder


class Answer(BaseModel):
    text: str
    cited: list[str]  # the ids of the passages used
    abstained: bool  # true when the passages do not answer


store = InMemoryVectorStore(BgeEmbedder())
store.add_documents(
    [
        Document(id="hours#1", page_content="The help desk is open from 9 to 17 on weekdays."),
        Document(id="hours#2", page_content="The help desk is closed on public holidays."),
    ]
)
retriever = store.as_retriever(search_kwargs={"k": 2})
model = init_chat_model("google_genai:gemini-3.5-flash-lite").with_structured_output(Answer)

question = "When is the help desk open?"
recorder = TraceRecorder()  # one for each question
documents = retriever.invoke(question, config={"callbacks": [recorder]})

context = "\n".join(f"[{recorder.id_of(d)}] {d.page_content}" for d in documents[:1])
answer = model.invoke(
    f"Answer from these passages and cite their ids.\n{context}\n\nQuestion: {question}"
)

trace = recorder.trace(
    question=question,
    context_k=1,  # you showed the model the first 1
    cited=answer.cited,
    abstained=answer.abstained,
    answer=answer.text,
)
append_trace("traces.jsonl", trace)
print(diagnose(trace).type)  # cannot_tell until you say which source was right
```

Then open `traces.jsonl`, find the line of the wrong answer, add what only you know, and run `report`:

```json
"expected_sources": ["hours#1"]
```

For a question your documents do not answer, add `"answerable": false` instead.

What to know before you rely on it:

- **The recorder sees LangChain retrievers only.** Use `store.as_retriever()`, not `store.similarity_search()`. If nothing was recorded, `trace()` raises an error rather than report a miss.
- **Ids.** The recorder takes `metadata["id"]`, or else the document's own `id`. `TraceRecorder(id_key="chunk_id")` reads another field. A vector store may give random ids to documents you add without one, and those will not match what you expect.
- **Show the model the same ids.** Build your prompt with `recorder.id_of(document)`. If the model sees one id and the trace holds another, a correct citation looks invented.
- **Reranking or trimming.** When one retriever wraps another, such as a reranker, the recorder keeps both what was found and what was returned. If your own code reorders, drops or trims passages after the search, pass `shown=[ids]` instead of `context_k`.
- **A retriever that reranks inside itself** shows only its result, so a passage it dropped looks like one it never found.
- **More than one search.** If a run searches twice with different results, say which one fed the answer: `search=0`, `search=1`, or `search=-1` for the last.
- **A LangChain chain or a LangGraph graph** can take the recorder in its own `config`, and the retrievers inside it report to it.
- **Privacy.** A trace holds the question and, if you pass it, the answer. Treat the file like your logs. `.gitignore` leaves `*.jsonl` out, except the sample.

Apps that do not use LangChain can write the JSON lines themselves.

## The trace

One JSON object per line. A wrong type or a misspelt field is an error with the line number, not a value that is quietly ignored.

| Field | Needed | Meaning |
|---|---|---|
| `id` | yes | Any name for this trace |
| `question` | yes | What was asked |
| `retrieved` | yes | Ids the search found, best first. `[]` if it found nothing |
| `context_k` or `shown` | one of the two | The model saw the first `context_k` of `retrieved`, or exactly the ids in `shown` |
| `cited` | yes | Ids the answer cited |
| `abstained` | yes | True if it declined to answer |
| `expected_sources` | you add it | Ids a right answer needs. Any one of them is enough to judge search and ranking |
| `answerable` | you add it | `false` when your documents do not answer the question |
| `answer` | no | The answer text, printed on the card |
| `meta` | no | Your own notes, such as the model or prompt version. The rules do not read it |

## Result types

Checked in this order. The first match is the type.

| Type | When | Look at |
|---|---|---|
| `pass` | Not answerable, and it declined | |
| `answered_unanswerable` | Not answerable, but it answered | The instruction to decline |
| `citation_not_in_context` | It cites an id it was not shown | Citation checking |
| `retrieval_miss` | No expected source was found | Splitting, indexing, search |
| `ranked_out` | Found, but not shown to the model | Ranking, number of passages |
| `refused_with_evidence` | The source was shown, but it declined | The answering instructions |
| `evidence_ignored` | The source was shown, but not cited | Read the answer |
| `needs_grounding_review` | An expected source was shown and cited | Compare the answer with the source |

`needs_grounding_review` is not a pass. Code cannot decide whether an answer is true to its source.

`cannot_tell` is not a failure type. It means the trace does not yet say which source was right, so search and ranking cannot be judged. An invented citation is still reported.

A card can carry an `Also` line for a second problem the first match would hide: an expected source that was never found or not shown, an invented citation, or whether declining was right.

## How it works: from trace to failure type

```text
your app --> retriever --> model --> answer
                 |                     |
           TraceRecorder    cited, abstained (you pass them in)
                 |                     |
                 +------> trace <------+
                            |  add expected_sources
                            v
                     fixed rules --> table and cards
```

## Choose a model

Only `ask` calls a model. Set `MODEL_PROVIDER` and `MODEL_NAME` in `.env`.

| `MODEL_PROVIDER` | Install |
|---|---|
| `openai` (default) | `pip install -e ".[demo]"` |
| `anthropic` | `pip install -e ".[demo,anthropic]"` |
| `google_genai` | `pip install -e ".[demo,google]"` |
| `groq` | `pip install -e ".[demo,groq]"` |
| `llamaindex:openai` | `pip install -e ".[demo,llamaindex]"` |
| `custom` | `pip install -e ".[demo]"`, and set `MODEL_FACTORY=module:function` |

## Configuration

`ask` reads `.env` in the folder you run it from. `report` reads no settings.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PROVIDER` | `openai` | See the table above |
| `MODEL_NAME` | `gpt-6-luna` | The provider's model name |
| `MODEL_API_KEY` | empty | Your key. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` and `GROQ_API_KEY` work too |
| `MODEL_FACTORY` | empty | Only for `custom` |
| `MODEL_TIMEOUT_SECONDS` | `60` | How long to wait for the model |

The command ends with exit code 0 when it ran, whatever the diagnosis, and 2 for bad input, a setup problem or a failed model call.

## With uv

```bash
uv sync                      # enough for report and the tests
uv sync --extra demo         # adds what ask needs
uv sync --extra demo --extra google   # name every extra you use in one command
uv run python -m rag_diagnose report examples/traces.jsonl
```

## Tests and linting

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

78 tests. They need no key and no download: the model and the embedder in them are fakes that live in `tests/`.

**What has been checked.** `ask` and the script above were run with `google_genai` (`gemini-3.5-flash-lite`) and the local `bge` model, on Linux. On 2026-12-30 `ask` was also run with `openai` with `gpt-6-luna`, twice with three passages (`needs_grounding_review`) and twice with `--context-k 1` (`ranked_out`). The other providers were not called. macOS and Windows were not tried.

## Project layout

```text
rag_diagnose/
  trace.py       the trace format, reading and writing
  rules.py       the fixed rules
  report.py      table and cards
  recorder.py    TraceRecorder
  rag.py         the small RAG behind ask
  shop.py        sample passages
  providers/     the chat model for ask
examples/        eight sample traces, one for each result
tests/
```

## What is not included

No testing of a whole question set, no score, no model that judges answers, no automatic fixes, no storing of traces, no client report, no screen, and no recorder for frameworks other than LangChain.

## Taking it further

To use this for real you would add: recording a trace for every answer, a place to keep them, a question set from your own documents, and a report your client can read.

## Free kit or full kit

| | This free kit | [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=rag-answer-diagnosis-starter) |
|---|---|---|
| What it is | A command line tool that explains one failed answer | Complete applications for retrieval-augmented generation, delivered as source code you host |
| Your documents | Your own trace, or sample passages in the demo | Document ingestion |
| Interface | API only | A chat interface that answers from your own documents |

The full kit column comes from the category page. Each kit differs.

## FAQ

**Does it need an API key?**
No, not to diagnose a recorded answer. Only the live demo, `ask`, calls a model.

**Does it use an LLM to judge answers?**
No. The types come from fixed rules. Whether an answer is true to its source needs a person, which is why the best result for an answered question is `needs_grounding_review`.

**Can I use it without LangChain?**
Yes. Write the trace as JSON lines yourself and run `report`. Only the recorder and the `ask` demo use LangChain.

**Can I use it in a commercial project?**
Yes. It is MIT licensed.

## Learn more

- Guide: [How to Diagnose One Failed RAG Answer](https://www.boilershelf.com/articles/diagnose-failed-rag-answer?utm_source=github&utm_medium=readme&utm_campaign=rag-answer-diagnosis-starter)
- Full applications: [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=rag-answer-diagnosis-starter) are paid source code for complete RAG applications.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=rag-answer-diagnosis-starter)

## Contributing

Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE).
