"""Evaluate retrieval separately from claim support and answer correctness."""
import argparse
import csv
import json
import re
from pathlib import Path
from raglab.engine import Config, Engine
from raglab.generator import generate_from_env

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "data" / "benchmark.json"

def normalize(s):
    return " ".join(re.findall(r"[a-z0-9]+(?:\.\d+)?", s.lower()))

def fact_present(fact, answer):
    # Whole normalized phrase match: avoids treating 75 as a match for 175.
    return (" " + normalize(fact) + " ") in (" " + normalize(answer) + " ")

def evaluate(config, rows, mode="extractive"):
    engine = Engine(config)
    details = []
    for row in rows:
        output = engine.answer(row["question"]) if mode=="extractive" else generate_from_env(engine,row["question"])
        gold = set(row["gold_docs"])
        found = {c["doc_id"] for c in output["retrieved"]}
        allowed_ids = {s.id for c,_ in engine.retrieve(row["question"]) for s in c.sentences}
        claims = output["claims"]
        valid_quotes = [c["source_id"] in allowed_ids and c["quote"] == engine.by_id[c["source_id"]].text for c in claims]
        supported = [valid and c["text"] == c["quote"] for valid,c in zip(valid_quotes,claims)]
        facts_found = sum(fact_present(f, " ".join(c["text"] for c in claims)) for f in row["facts"])
        full = (not output["abstained"] and facts_found == len(row["facts"])) if row["answerable"] else output["abstained"]
        details.append({
            "id":row["id"],"split":row["split"],"type":row["type"],"question":row["question"],
            "answerable":row["answerable"],"gold_docs":";".join(row["gold_docs"]),
            "retrieved_docs":";".join(dict.fromkeys(c["doc_id"] for c in output["retrieved"])),
            "hit":int(bool(gold & found)) if gold else None,
            "recall":len(gold & found)/len(gold) if gold else None,
            "all_docs_hit":int(gold <= found) if gold else None,
            "abstained":output["abstained"],"claim_count":len(claims),
            "valid_quotes":sum(valid_quotes),"verbatim_supported_claims":sum(supported),
            "fact_count":len(row["facts"]),"facts_found":facts_found,"passed":bool(full),
            "coverage":output["coverage"],"gold_facts":";".join(row["facts"]),
            "answer":output["answer"],"citations":";".join(c["source_id"] for c in claims)
        })
    answerable = [d for d in details if d["answerable"]]
    unanswerable = [d for d in details if not d["answerable"]]
    def mean(seq):
        return round(sum(seq)/len(seq),4) if seq else None
    def ratio(a,b):
        return round(a/b,4) if b else None
    n_claims = sum(d["claim_count"] for d in details)
    summary = {
        "method":config.method,"chunk_size":config.chunk_size,"top_k":config.top_k,
        "threshold":config.min_coverage,"mode":mode,"questions":len(details),
        "answerable_questions":len(answerable),"unanswerable_questions":len(unanswerable),
        "retrieval_hit_rate":mean([d["hit"] for d in answerable]),
        "retrieval_doc_recall":mean([d["recall"] for d in answerable]),
        "all_gold_docs_rate":mean([d["all_docs_hit"] for d in answerable]),
        "citation_integrity":ratio(sum(d["valid_quotes"] for d in details),n_claims),
        "verbatim_faithfulness":ratio(sum(d["verbatim_supported_claims"] for d in details),n_claims) if mode=="extractive" else None,
        "answered_rate":mean([not d["abstained"] for d in details]),
        "answerable_fact_recall":ratio(sum(d["facts_found"] for d in answerable),sum(d["fact_count"] for d in answerable)),
        "answerable_pass_rate":mean([d["passed"] for d in answerable]),
        "unanswerable_abstention":mean([d["abstained"] for d in unanswerable]),
        "overall_pass_rate":mean([d["passed"] for d in details])
    }
    return summary, details

def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["dev","test","all"],default="test")
    p.add_argument("--mode",choices=["extractive","llm"],default="extractive")
    p.add_argument("--method",choices=["bm25","tfidf"],default="bm25")
    p.add_argument("--chunk-size",type=int,default=2)
    p.add_argument("--top-k",type=int,default=4)
    p.add_argument("--threshold",type=float,default=.46)
    p.add_argument("--single",action="store_true",help="Evaluate only the specified configuration.")
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args = p.parse_args()
    rows = [r for r in json.loads(BENCHMARK.read_text()) if args.split=="all" or r["split"]==args.split]
    configs = [Config(args.method,args.chunk_size,args.top_k,args.threshold)] if args.single or args.mode=="llm" else [Config(m,c,k,args.threshold) for m in ("bm25","tfidf") for c,k in ((1,4),(2,4),(3,4),(2,2),(2,1))]
    args.out.mkdir(parents=True,exist_ok=True)
    summaries = []
    all_details = []
    for config in configs:
        summary,details = evaluate(config,rows,args.mode)
        summary["split"] = args.split
        summaries.append(summary)
        label = f"{config.method}-c{config.chunk_size}-k{config.top_k}"
        all_details.extend([{"config":label,**d} for d in details])
    prefix = f"{args.split}_{args.mode}"
    write_csv(args.out/f"{prefix}_summary.csv",summaries)
    write_csv(args.out/f"{prefix}_details.csv",all_details)
    (args.out/f"{prefix}_summary.json").write_text(json.dumps(summaries,indent=2)+"\n",encoding="utf-8")
    keys = ["method","chunk_size","top_k","retrieval_hit_rate","retrieval_doc_recall","verbatim_faithfulness","answerable_pass_rate","unanswerable_abstention","overall_pass_rate"]
    print(" | ".join(keys))
    for s in summaries:
        print(" | ".join(f"{s[k]:.1%}" if isinstance(s[k],float) else str(s[k]) for k in keys))
    print(f"Detailed results written to {args.out.resolve()}")
if __name__=="__main__":
    main()
