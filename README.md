# CampusGPT — RAG Answer Quality Lab

A local, explainable campus-policy question answering system and evaluation harness, built for the **UrSpayce AI Labs RAG Answer Quality Lab**. The objective is to measure where retrieval and answer quality succeed or fail, not merely to make a chatbot.

**Data disclaimer:** the 24 bundled documents describe a fictional university. The policies and credit-denominated fees are synthetic examples, not actual university rules.

## Quick start

Requirements: Python 3.10+ and a modern web browser. No package installs, API key, GPU or Internet access are required for the offline demo.

1. Extract the project folder.
2. Open the folder in VS Code (File → Open Folder) and open its integrated terminal.
3. Run:

```bash
python app.py
```

On Windows, use `py app.py` if `python` is not available.

Open **http://127.0.0.1:8000**. Try the provided examples, change the retrieval settings and view cited evidence and retrieved passages. Stop the server with Ctrl+C. If port 8000 is busy, run `python app.py --port 8001`.

### Evaluate and test

From the same folder:

```bash
python evaluate.py --split dev
python evaluate.py --split test
python -m unittest discover -s tests -v
```

Evaluation writes CSV and JSON results under `results/`. Select your own configuration, for example:

```bash
python evaluate.py --split test --single --method bm25 --chunk-size 2 --top-k 2 --threshold 0.46
```

## Architecture

```mermaid
flowchart TD
  A[24 Markdown documents] --> B[Sentence IDs and configurable chunks]
  B --> C[BM25 or TF-IDF index]
  Q[Question] --> C
  C --> D[Top K passages]
  D --> E[Evidence sentence selection]
  E --> F{Enough query coverage?}
  F -->|Yes| G[Exact quoted answer with citations]
  F -->|No| H[Abstain]
  D --> I[Optional LLM synthesis with quote validation]
  G --> J[Evaluation harness]
  H --> J
  I --> J
```

The default system is **extractive retrieval-augmented Q&A**, not an LLM pretending to be a chatbot. BM25 and TF-IDF are sparse retrievers; neither uses neural embeddings. The engine ranks passages, reranks sentences against the question, selects up to two sentences, and refuses an answer when lexical evidence is weak. Each citation maps to an exact passage sentence ID. The UI exposes the context and threshold rather than hiding retrieval behavior.

The optional generative mode below adds actual LLM synthesis. Separating the deterministic baseline from LLM generation makes the comparison reproducible and demonstrates how retrieval can be evaluated independently of a model.

## Corpus and benchmark

- 24 original Markdown documents, 144 evidence sentences, 40 labelled questions.
- 10 development questions; 30 test questions (24 answerable and 6 unanswerable).
- Direct, paraphrased, exception, multi-document and missing-information queries.
- Each answerable question includes gold document IDs and short required fact phrases.
- The corpus and benchmark were authored together. The test split is a convenience split, not an independent external validation set; results must not be generalized.

## Metrics

| Metric | Calculation |
| --- | --- |
| Retrieval hit rate | Answerable questions with at least one gold document in the top K / all answerable questions |
| Document recall | Average fraction of gold documents retrieved, on answerable questions |
| All gold docs rate | Answerable questions with every required document retrieved / all answerable |
| Citation integrity | Claims with a verified, exact quote from a retrieved sentence / emitted claims |
| Verbatim faithfulness | Extractive claims exactly equal to their verified source sentence / emitted claims |
| Answerable pass rate | Answerable questions with all required fact phrases present and no abstention / all answerable |
| Unanswerable abstention | Correct abstentions / unanswerable questions |
| Overall pass | Questions meeting the relevant answerable or unanswerable criterion / all questions |

Verbatim faithfulness is a deliberately narrow grounding measure. A copied sentence can still be irrelevant, and phrase matching is not a semantic correctness judge. No metric is fabricated; `evaluate.py` computes them from its runs. Generated paraphrases need human entailment review and receive no automatic verbatim faithfulness score.

See **[results table](RESULTS.md)** and **[failure analysis](FAILURE_ANALYSIS.md)**.

## Optional LLM synthesis

To run with a chat-completions-compatible model endpoint, configure its **full endpoint URL** (ending in its chat-completions route), model name, and credentials where needed. Use a local model or a provider you trust. Endpoint behavior varies and was not live-tested; the request/response validation was unit-tested using a mock.

Linux/macOS:

```bash
export RAG_LLM_ENDPOINT="YOUR_FULL_CHAT_COMPLETIONS_URL"
export RAG_LLM_MODEL="YOUR_MODEL_NAME"
export RAG_LLM_API_KEY="YOUR_KEY_IF_REQUIRED"
python app.py --enable-llm
```

Windows PowerShell:

```powershell
$env:RAG_LLM_ENDPOINT="YOUR_FULL_CHAT_COMPLETIONS_URL"
$env:RAG_LLM_MODEL="YOUR_MODEL_NAME"
$env:RAG_LLM_API_KEY="YOUR_KEY_IF_REQUIRED"
python app.py --enable-llm
```

Select **LLM synthesis** in the sidebar. It sends the user question and retrieved passages to the configured endpoint; do not send private data without permission. The adapter requires a JSON claims array and rejects incorrect quotation/source IDs. Quotation validity does not prove semantic entailment. Treat corpus content as untrusted, and do not use the system for high-stakes advice.

Run a generative evaluation only after configuring a model (may incur provider usage):

```bash
python evaluate.py --split test --mode llm --single --chunk-size 2 --top-k 2
```

The local UI binds to loopback only. It is not a production-hosted or authenticated web application.

## Project layout

```text
CampusGPT/
  app.py                  Local HTTP web app
  evaluate.py             Evaluation harness
  raglab/                 Corpus, retrieval, evidence selection, LLM adapter
  data/documents/         24 fictional source documents
  data/benchmark.json     Labelled evaluation questions
  web/                    Responsive frontend
  results/                Reproducible CSV/JSON outputs
  tests/                  Automated checks
  RESULTS.md              Comparison table and analysis
  FAILURE_ANALYSIS.md      One-page failure report
  AI_DISCLOSURE.md         AI contribution disclosure
```

## AI-native track disclosure

ChatGPT generated the initial implementation, synthetic policies, benchmark, interface, tests and write-ups. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md). The submitting student should run the code, inspect the output and explain the decisions honestly. Do not claim manual authorship or independent evaluation of work you did not perform.

## Publish to GitHub

After running and reviewing the project, create an empty public repository named `CampusGPT-RAG-Quality-Lab` on GitHub. From the project folder:

```bash
git init
git add .
git commit -m "Build CampusGPT RAG answer quality lab"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CampusGPT-RAG-Quality-Lab.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. Do not commit credentials. Submit the public repository URL in the lab form. The project is not yet published.
