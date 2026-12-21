# CampusGPT RAG Quality Lab

A question-answering system for campus policies, with an evaluation harness that
measures **where retrieval works, where answers fail, and when the system should
say "I don't know."**

> **Key finding:** at least one correct document was retrieved for all 24
> answerable test questions, but the system wrongly answered 3 of the 6
> unanswerable ones. Good retrieval did not guarantee safe answers.

## Why this project?

A student may ask about a fee, deadline or hostel rule. A wrong answer that sounds
confident can be worse than no answer. This project asks three questions:

1. Did the system find the right document?
2. Is the answer backed by an exact source sentence?
3. Does it decline when the documents don't contain the answer?

## How it works

```mermaid
flowchart LR
    A[Policy documents] --> B[Sentence chunks]
    B --> C[Retriever]
    Q[Question] --> C
    C --> D[Select evidence sentences]
    D --> E{Enough evidence?}
    E -- Yes --> F[Answer with citations]
    E -- No --> G[Abstain]
```

1. **Chunking:** policy documents are split into small groups of sentences.
2. **Retrieval:** the question is matched against those chunks.
3. **Evidence selection:** up to two relevant sentences are chosen.
4. **Coverage check:** weak word overlap with the question triggers abstention.
5. **Answer:** the evidence is returned with exact sentence IDs as citations.

The default mode is **extractive**: it copies source sentences instead of
generating text. This makes each answer easy to trace.

### Retrieval options

| Method | How it matches | Main trade-off |
|---|---|---|
| `bm25` (default) | Weighted keywords | Fast and explainable, weak on paraphrases |
| `tfidf` | Keyword vectors | Simple baseline, also weak on paraphrases |
| `semantic` | Sentence embeddings | Handles paraphrases, needs a model |
| `hybrid` | Combined rankings | Can use both signals, but is more complex |

An optional cross-encoder reranker is available with `--rerank`.

## Dataset

| Item | Count |
|---|---:|
| Fictional policy documents | 24 |
| Evidence sentences | 144 |
| Labelled questions | 40 |
| Development questions | 10 |
| Test questions | 30 (24 answerable, 6 unanswerable) |

All policies are fictional and should not be used as real campus advice.

## Results

Reference setup: BM25, two sentences per chunk, `top_k=2`, threshold `0.46`.

| Metric | Result |
|---|---:|
| Overall pass rate | 26/30 (86.7%) |
| Answerable questions passed | 23/24 (95.8%) |
| Unanswerable questions declined | 3/6 (50.0%) |
| Answerable questions with a correct document retrieved | 24/24 (100%) |
| Verbatim faithfulness | 100% |

With only 30 questions, the approximate 95% confidence interval for the overall
pass rate is 70–95%. For abstention it is 19–81%.

**Verbatim faithfulness** means the answer was copied exactly from a retrieved
passage. It does not mean the answer was relevant or correct.

### Effect of retrieving more passages

| Top K | Answerable passed | Unanswerable declined |
|---:|---:|---:|
| 1 | 83.3% | 66.7% |
| 2 | 95.8% | 50.0% |
| 4 | 95.8% | 33.3% |

Moving from 1 to 2 passages improved answers but reduced abstention. Moving from
2 to 4 reduced abstention again without improving the answerable pass rate.
This is why the reference setup uses `top_k=2`.

## What failed?

| Question | Wrong behaviour | Likely cause |
|---|---|---|
| Court booking duration | Returned the booking procedure | Repeated keywords outranked the 90-minute sentence |
| Number of AC hostel rooms | Returned room-change rules | Shared hostel vocabulary |
| Placement coordinator's name | Returned profile instructions | Topic matched, but no person was named |
| Football field fee | Returned a revaluation fee | Generic word "fee" matched |

The first question was answerable. The other three should have been declined.
**Topic similarity is not the same as having the answer.** See
[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) for details.

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/05aditiS/campusgpt-rag-quality-lab.git
cd campusgpt-rag-quality-lab
pip install -r requirements.txt
python app.py
```

Open `http://localhost:8000`.

### Run the evaluation

```bash
# Reference setup
python evaluate.py --split test --method bm25 --chunk-size 2 --top-k 2 --threshold 0.46 --single

# Compare all retrieval methods
python evaluate.py --split test --all-methods
```

`evaluate.py` defaults to `top_k=4`, so set `--top-k 2` to use the reference
value. Summary and per-question results are saved as CSV and JSON in `results/`.

### Run the tests

```bash
python -m unittest discover -s tests
```

### Optional LLM mode

The project can send retrieved evidence to a chat-completions endpoint. See
`.env.example` for configuration. This path has only been tested with a mock, so
no LLM quality results are claimed.

## Project structure

```text
.github/workflows/    GitHub Actions workflows
data/                 Policies and labelled questions
docs/                 Supporting documentation
raglab/               Retrieval and answer code
results/              Saved evaluation outputs
tests/                Automated tests
web/                  Browser interface
app.py                Local web server
evaluate.py           Evaluation script
FAILURE_ANALYSIS.md   Investigation of failed cases
RESULTS.md            Detailed results
AI_DISCLOSURE.md      How AI was used
```

## Limitations

- The policies are fictional, and the test set is small.
- The documents and questions were created together, so the test is not independent.
- Phrase matching may reject valid paraphrases or accept incomplete answers.
- Semantic faithfulness is not evaluated yet.
- The app is a local demo without authentication, not a production service.

## Next steps

- [ ] Build a larger, independently written benchmark from real public policies
- [ ] Check that evidence answers the question, not just matches its topic
- [ ] Report a full comparison of retrieval methods
- [ ] Evaluate a live LLM against the extractive baseline
- [ ] Add human labels for correctness and evidence support

## AI use

ChatGPT generated the initial implementation, data and tests. See
[AI_DISCLOSURE.md](AI_DISCLOSURE.md) for details.

## License

[MIT](LICENSE)
