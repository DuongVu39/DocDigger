# DocDigger

DocDigger answers questions about HOA / strata documents (bylaws, meeting
minutes, notices) using Retrieval-Augmented Generation. The language model and
embeddings run locally through [Ollama](https://ollama.com), and the workflow is
orchestrated with [LangGraph](https://github.com/langchain-ai/langgraph).

**Status:** working prototype. See [Progress](#progress) and [TODO](#todo).

## How it works

1. **Retrieve** the closest chunks from a local FAISS index.
2. **Grade** each chunk for relevance. If any chunk is irrelevant, run a
   **web search** (Tavily) and add the results to the context.
3. **Generate** an answer that cites its source documents.
4. **Check** that the answer is grounded in the context and answers the question.
   If not, search the web and generate again.

![Target architecture](img/architecture.png)

The diagram shows the target design. The initial *Routing* step is implemented
but not connected: every question currently starts at *Retrieve*. An ungrounded
answer also goes through web search before it is regenerated.

> **Privacy:** documents, embeddings and model calls stay on your machine. When
> web search runs, your question is sent to Tavily. If you enable Langfuse
> tracing, questions, retrieved text and answers are sent to your Langfuse host.

## Getting started

### Prerequisites

- Python 3.12 and [Poetry](https://python-poetry.org)
- Ollama, with the two default models:
  ```bash
  ollama pull llama3.1
  ollama pull nomic-embed-text
  ```
- For scanned PDFs only: Tesseract and Ghostscript
  (`brew install tesseract ghostscript`)

### Install and configure

```bash
poetry install
mkdir -p conf/local
cp conf/base/hoa_index.yml conf/local/hoa_index.yml
```

Create a `.env` file in the project root:

```bash
TAVILY_API_KEY=...        # needed for web search
```

| Variable | Purpose | Default |
| --- | --- | --- |
| `TAVILY_API_KEY` | Web search | none |
| `HOA_INDEX_CONFIG` | Path to the index config | `conf/local/hoa_index.yml` |
| `DOC_DIGGER_EMBEDDING_MODEL` | Ollama embedding model | `nomic-embed-text` |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Optional tracing of command-line runs; `langfuse` must be installed separately | none |

`.env`, `conf/local/`, `data/` and the generated index are ignored by Git. Keep
secrets and private documents there.

### Run

Run these from the project root:

```bash
# 1. Put .pdf, .txt or .md files in data/hoa_docs, then build the index
poetry run python src/index_hoa_docs.py --config conf/local/hoa_index.yml

# 2. Start the chat app (includes the Vector Store Inspector page)
poetry run streamlit run src/app.py

# Or ask one question from the command line
poetry run python src/graph_build.py "What are the pet restrictions in my building?"
```

An existing index is reused as is. After adding or changing documents, delete
`hoa_faiss_index.bin` and `hoa_faiss_store.pkl` before indexing again.

### Test

```bash
poetry run pytest
```

The tests are offline: model, embedding and web-search calls are stubbed.

## Project structure

| Path | Contents |
| --- | --- |
| `src/app.py` | Streamlit chat app |
| `src/pages/Vector_Store_Inspector.py` | Page for browsing and querying the index |
| `src/graph_build.py` | Workflow graph and command-line entry point |
| `src/langgraph_process.py` | Workflow state, nodes and routing decisions |
| `src/create_agents.py` | Prompts for the grader, generator and router |
| `src/index_hoa_docs.py` | Indexing command |
| `src/data_manipulation.py` | Document loading, OCR, chunking and FAISS storage |
| `src/config.py`, `src/utils.py` | Config loading; text splitter and embeddings |
| `src/index_data.py` | Original web-page demo, not used by the HOA pipeline |
| `conf/base/` | Config templates |
| `tests/` | Unit and integration tests |
| `DESIGN.md` | Original design plan |

## Progress

- [x] Ingest PDF, text and Markdown files, with OCR for scanned PDFs
- [x] Build, save and reload a FAISS index with source, type and year metadata
- [x] Retrieval, relevance grading and web-search fallback
- [x] Grounding and usefulness checks on answers
- [x] Streamlit chat app and Vector Store Inspector
- [x] Offline test suite and GitHub Actions workflow

## TODO

**Correctness**

- [ ] Confirm a full live run. Each stage up to answer generation has run against
      Ollama, but the final checks have only been tested with stubs.
- [ ] Limit retries. An answer that keeps failing its checks loops until
      LangGraph's recursion limit raises an error.
- [ ] Specify the JSON output format in the generation prompt. The app expects an
      `answer` key that the prompt never asks for.
- [ ] Handle an empty retrieval. With no index or no matches, the workflow
      generates from empty context instead of searching the web.
- [ ] Rewrite the router prompt for HOA topics, then connect `route_question`.
- [ ] Fill in the `section` and `date` metadata. The prompt requires them in
      citations, but indexing does not extract them.
- [ ] Give web results a source URL so they can be cited.

**Performance and usability**

- [ ] Reduce response time: each retrieved chunk needs its own model call
      (about 35 seconds in one local test), and the index is reloaded for every question.
- [ ] Detect changed documents and update the index automatically.
- [ ] Add app controls for choosing a corpus and turning web search off.

**Quality and maintenance**

- [ ] Build a set of HOA questions with expected answers and measure retrieval
      and answer quality.
- [ ] Add a compatible `langfuse` version as an optional dependency.
- [ ] Remove `index_data.py` with its `chromadb` and `gpt4all` dependencies, or
      support it properly.
- [ ] Upgrade LangChain and LangGraph, and replace deprecated calls.

## License

See [LICENSE](LICENSE).
