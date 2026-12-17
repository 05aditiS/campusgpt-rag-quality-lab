"""Evaluate retrieval and answer quality from actual local runs."""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from raglab.engine import Config, Engine
from raglab.generator import generate_from_env

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "data" / "benchmark.json"
SYNTHETIC = ROOT / "data" / "synthetic_eval.json"


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower()))


def fact_present(fact, answer):
    return (" " + normalize(fact) + " ") in (" " + normalize(answer) + " ")


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def ratio(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = round((len(values) - 1) * fraction)
    return round(values[index], 3)


def evaluate(config, rows, mode="extractive"):
    engine = Engine(config)
    details = []
    for row in rows:
        started = time.perf_counter()
        output = (
            engine.answer(row["question"])
            if mode == "extractive"
            else generate_from_env(engine, row["question"])
        )
        latency_ms = (time.perf_counter() - started) * 1000
        gold = set(row["gold_docs"])
        found = {c["doc_id"] for c in output["retrieved"]}
        ranked_doc_ids = [c["doc_id"] for c in output["retrieved"]]
        allowed_ids = {
            sentence.id
            for chunk, _ in engine.retrieve(row["question"])
            for sentence in chunk.sentences
        }
        claims = output["claims"]
        valid_quotes = [
            claim["source_id"] in allowed_ids
            and claim["quote"] == engine.by_id[claim["source_id"]].text
            for claim in claims
        ]
        supported = [
            valid and claim["text"] == claim["quote"]
            for valid, claim in zip(valid_quotes, claims)
        ]
        facts_found = sum(
            fact_present(fact, " ".join(claim["text"] for claim in claims))
            for fact in row["facts"]
        )
        full = (
            (not output["abstained"] and facts_found == len(row["facts"]))
            if row["answerable"]
            else output["abstained"]
        )
        first_relevant_rank = next(
            (
                rank
                for rank, doc_id in enumerate(ranked_doc_ids, 1)
                if doc_id in gold
            ),
            None,
        )
        answer_relevance = (
            facts_found / len(row["facts"])
            if row["answerable"] and row["facts"]
            else None
        )
        details.append({
            "id": row["id"],
            "split": row["split"],
            "type": row["type"],
            "synthetic": bool(row.get("synthetic", False)),
            "source": row.get("source", "bundled_benchmark"),
            "question": row["question"],
            "answerable": row["answerable"],
            "gold_docs": ";".join(row["gold_docs"]),
            "retrieved_docs": ";".join(
                dict.fromkeys(c["doc_id"] for c in output["retrieved"])
            ),
            "hit_at_k": int(bool(gold & found)) if gold else None,
            "precision_at_k": (
                len(gold & found) / config.top_k if gold else None
            ),
            "recall_at_k": len(gold & found) / len(gold) if gold else None,
            "mrr": 1 / first_relevant_rank if first_relevant_rank else None,
            "all_docs_hit": int(gold <= found) if gold else None,
            "abstained": output["abstained"],
            "claim_count": len(claims),
            "valid_quotes": sum(valid_quotes),
            "verbatim_supported_claims": sum(supported),
            "exact_quote_integrity": (
                ratio(sum(valid_quotes), len(claims)) if claims else None
            ),
            "answer_faithfulness": (
                ratio(sum(valid_quotes), len(claims)) if claims else None
            ),
            "semantic_faithfulness": None,
            "semantic_faithfulness_status": "not_evaluated",
            "answer_relevance": answer_relevance,
            "fact_count": len(row["facts"]),
            "facts_found": facts_found,
            "passed": bool(full),
            "coverage": output["coverage"],
            "latency_ms": round(latency_ms, 3),
            "gold_facts": ";".join(row["facts"]),
            "answer": output["answer"],
            "citations": ";".join(claim["source_id"] for claim in claims),
            "mode": output["mode"],
        })

    answerable = [detail for detail in details if detail["answerable"]]
    unanswerable = [detail for detail in details if not detail["answerable"]]
    claim_count = sum(detail["claim_count"] for detail in details)
    summary = {
        "method": config.method,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "top_k": config.top_k,
        "threshold": config.min_coverage,
        "rerank": config.rerank,
        "mode": mode,
        "questions": len(details),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "retrieval_hit_rate_at_k": mean(
            detail["hit_at_k"] for detail in answerable
        ),
        "precision_at_k": mean(
            detail["precision_at_k"] for detail in answerable
        ),
        "recall_at_k": mean(
            detail["recall_at_k"] for detail in answerable
        ),
        "mrr": mean(detail["mrr"] for detail in answerable),
        "retrieval_hit_rate": mean(
            detail["hit_at_k"] for detail in answerable
        ),
        "retrieval_doc_recall": mean(
            detail["recall_at_k"] for detail in answerable
        ),
        "all_gold_docs_rate": mean(
            detail["all_docs_hit"] for detail in answerable
        ),
        "citation_integrity": ratio(
            sum(detail["valid_quotes"] for detail in details),
            claim_count,
        ),
        "answer_faithfulness": mean(
            detail["answer_faithfulness"]
            for detail in details
            if detail["answer_faithfulness"] is not None
        ),
        "exact_quote_integrity": mean(
            detail["exact_quote_integrity"]
            for detail in details
            if detail["exact_quote_integrity"] is not None
        ),
        "semantic_faithfulness": None,
        "semantic_faithfulness_status": "not_evaluated",
        "answer_relevance": mean(
            detail["answer_relevance"]
            for detail in answerable
            if detail["answer_relevance"] is not None
        ),
        "verbatim_faithfulness": (
            ratio(
                sum(detail["verbatim_supported_claims"] for detail in details),
                claim_count,
            )
            if mode == "extractive"
            else None
        ),
        "answered_rate": mean(
            not detail["abstained"] for detail in details
        ),
        "answerable_fact_recall": ratio(
            sum(detail["facts_found"] for detail in answerable),
            sum(detail["fact_count"] for detail in answerable),
        ),
        "answerable_pass_rate": mean(
            detail["passed"] for detail in answerable
        ),
        "correct_abstention_rate": mean(
            detail["abstained"] for detail in unanswerable
        ),
        "unanswerable_abstention": mean(
            detail["abstained"] for detail in unanswerable
        ),
        "overall_pass_rate": mean(detail["passed"] for detail in details),
        "response_latency_mean_ms": mean(
            detail["latency_ms"] for detail in details
        ),
        "response_latency_p95_ms": percentile(
            [detail["latency_ms"] for detail in details],
            .95,
        ),
    }
    return summary, details


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    parser.add_argument(
        "--method",
        choices=["bm25", "tfidf", "semantic", "hybrid", "all"],
        default="bm25",
    )
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--chunk-overlap", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=.46)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--all-methods", action="store_true")
    parser.add_argument("--include-synthetic", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--rerank-pool-size", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.single and args.all_methods:
        parser.error("--single and --all-methods cannot be combined.")
    if args.single and args.method == "all":
        parser.error("Select a specific method with --single.")

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    synthetic = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
    if args.synthetic_only:
        rows = synthetic
    else:
        rows = [
            row
            for row in benchmark
            if args.split == "all" or row["split"] == args.split
        ]
        if args.include_synthetic:
            rows.extend(synthetic)

    methods = (
        [args.method]
        if args.single
        else (
            ["bm25", "tfidf", "semantic", "hybrid"]
            if args.all_methods
            else ["bm25", "tfidf"]
        )
    )
    if args.mode == "llm" and not args.single:
        parser.error("LLM evaluation requires --single.")
    configs = [
        Config(
            method=method,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            top_k=args.top_k,
            min_coverage=args.threshold,
            rerank=args.rerank,
            semantic_model=args.semantic_model,
            reranker_model=args.reranker_model,
            rerank_pool_size=args.rerank_pool_size,
            rrf_k=args.rrf_k,
        )
        for method in methods
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    all_details = []
    for config in configs:
        summary, details = evaluate(config, rows, args.mode)
        summary["split"] = "synthetic" if args.synthetic_only else args.split
        summaries.append(summary)
        label = f"{config.method}-c{config.chunk_size}-o{config.chunk_overlap}-k{config.top_k}"
        all_details.extend([{"config": label, **detail} for detail in details])

    prefix = f"{args.split}_{args.mode}"
    if args.synthetic_only:
        prefix = f"synthetic_{args.mode}"
    write_csv(args.out / f"{prefix}_summary.csv", summaries)
    write_csv(args.out / f"{prefix}_details.csv", all_details)
    (args.out / f"{prefix}_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / f"{prefix}_details.json").write_text(
        json.dumps(all_details, indent=2) + "\n",
        encoding="utf-8",
    )
    keys = [
        "method",
        "chunk_size",
        "top_k",
        "retrieval_hit_rate_at_k",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "answer_faithfulness",
        "answer_relevance",
        "correct_abstention_rate",
        "response_latency_mean_ms",
    ]
    print(" | ".join(keys))
    for summary in summaries:
        print(
            " | ".join(
                f"{summary[key]:.1f} ms"
                if key == "response_latency_mean_ms"
                else f"{summary[key]:.1%}"
                if isinstance(summary[key], float)
                else str(summary[key])
                for key in keys
            )
        )
    print(f"Detailed results written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
