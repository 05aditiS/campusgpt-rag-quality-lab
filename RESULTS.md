# Results table

Measured with the bundled 30-question test split (24 answerable, 6 unanswerable). Each configuration uses coverage threshold 0.46 and at most two exact evidence claims. The evaluation was executed, not estimated.

| Retriever | Chunk sentences | K | Hit rate | Doc recall | All docs | Verbatim faithfulness | Answerable pass | Abstention | Overall pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 1 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 33.3% | 83.3% |
| BM25 | 2 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 33.3% | 83.3% |
| BM25 | 3 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 33.3% | 83.3% |
| BM25 (default) | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 50.0% | 86.7% |
| BM25 | 2 | 1 | 100.0% | 95.8% | 91.7% | 100.0% | 83.3% | 66.7% | 80.0% |
| TFIDF | 1 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 33.3% | 83.3% |
| TFIDF | 2 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 91.7% | 33.3% | 80.0% |
| TFIDF | 3 | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 91.7% | 33.3% | 80.0% |
| TFIDF | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 50.0% | 86.7% |
| TFIDF | 2 | 1 | 100.0% | 95.8% | 91.7% | 100.0% | 87.5% | 66.7% | 83.3% |

The default passes 23/24 answerable questions and correctly abstains on 3/6 unanswerable questions: 26/30 overall. 100% extractive faithfulness means all emitted claims are verbatim quotations; it does not mean all questions were answered correctly. With K=1, the hit-rate metric hides incomplete multi-document retrieval, so document recall and all-gold-document rate are also reported.

The development split contains 10 questions; the separate results are checked into `results/dev_extractive_summary.csv`. The best development overall pass rate was 90% for two-sentence chunks and K=1 (both retrievers); the default K=2 was retained for broader evidence coverage. These are exploratory ablations, not an independently validated model selection procedure.

See `results/test_extractive_details.csv` for per-question evidence, answer, and metric fields. Run `python evaluate.py --split test` to reproduce.
