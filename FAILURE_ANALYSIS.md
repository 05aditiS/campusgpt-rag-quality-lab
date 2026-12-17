# Failure analysis — CampusGPT

**Experiment:** 30 synthetic test questions, 24 original policy documents. Reference configuration: BM25, two sentences per chunk, top K = 2, coverage threshold = 0.46.

## What worked

The reference run retrieved at least one gold document for all 24 answerable questions; both multi-document questions also retrieved all gold documents. Every emitted extractive claim was an exact sentence from a retrieved passage (100% verbatim faithfulness). However, 26/30 questions passed (86.7%), not 100%.

## What failed and why

| Case | Actual failure | Likely cause |
|---|---|---|
| q23: duration of an outdoor court booking | Returned the reservation procedure, but not the 90-minute duration. | Reranker preferred repeated question terms and omitted the duration sentence. |
| q34: number of air-conditioned hostel rooms | Returned room-change rules. | Matching residence/hall/room vocabulary overrode missing factual evidence. |
| q35: name of placement coordinator | Returned placement profile instructions. | Matching placement terms did not establish the requested person's identity. |
| q37: football field fee | Returned a revaluation fee and an unrelated AI-use policy. | Generic fee/use terms pulled irrelevant documents over the coverage threshold. |

There were three wrong non-abstentions among six unanswerable questions (50% abstention). The 100% support figure measures exact copying, not relevance or truth beyond the synthetic corpus.

## Configuration trade-off

BM25 with one retrieved passage improved missing-answer abstention to 66.7% but lowered the answerable pass rate to 83.3%, with document recall falling to 95.8%. The two-passage default retains more cross-document evidence. Increasing K to four kept answerable pass at 95.8% while reducing correct abstention to 33.3%. More context can introduce irrelevant evidence.

## What I would improve next

Add a semantic reranker or dense retrieval; detect requested answer types (duration, fee, person, conditions); use an independently authored corpus and test set; label claim entailment and relevance through blinded manual review; calibrate abstention on development data; and compare a configured LLM against the extractive baseline.

**Limits:** documents and benchmark were authored together; the test split is not independent. Required-phrase matching can miss valid paraphrases or reward incomplete answers. The optional LLM path was mocked, not live-evaluated. Results are evidence only for the included test set.
