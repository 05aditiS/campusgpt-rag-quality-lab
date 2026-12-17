import io
import json
import os
import unittest
from unittest.mock import patch
from raglab.corpus import load_corpus, make_chunks
from raglab.engine import Engine, Config
from raglab.generator import generate, generate_from_env
from raglab.retrieval import rrf_fusion
from evaluate import evaluate, fact_present, BENCHMARK, SYNTHETIC

class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_corpus(self):
        docs=load_corpus()
        self.assertGreaterEqual(len(docs),20)
        self.assertEqual(sum(len(x) for x in docs.values()),144)
        self.assertEqual(sum(len(c.sentences) for c in make_chunks(docs,2)),144)

    def test_chunk_overlap(self):
        docs=load_corpus()
        chunks=make_chunks(docs,3,1)
        self.assertGreater(len(chunks),len(make_chunks(docs,3)))
        self.assertEqual(chunks[0].sentences[-1],chunks[1].sentences[0])

    def test_rrf_fusion(self):
        items=[("a",1.0),("b",0.5),("c",0.1)]
        fused=rrf_fusion([items,[("b",1.0),("a",0.5)]],rrf_k=0,key=lambda item:item)
        self.assertEqual([item for item,_ in fused],["a","b","c"])

    def test_semantic_and_hybrid_modes(self):
        class FakeSemanticIndex:
            def rank(self, query, top_k=None):
                return [("01_registration:c1",0.9),("02_attendance:c1",0.8)]
        engine=Engine(Config(method="semantic",top_k=2),embedding_index=FakeSemanticIndex())
        self.assertEqual(engine.retrieve("registration")[0][0].id,"01_registration:c1")
        hybrid=Engine(Config(method="hybrid",top_k=2),embedding_index=FakeSemanticIndex())
        self.assertGreaterEqual(len(hybrid.retrieve("registration")),1)

    def test_optional_reranker(self):
        class FakeReranker:
            def rank(self, question, candidates):
                return [(candidate,1.0) for candidate in reversed(candidates)]
        engine=Engine(Config(rerank=True,rerank_pool_size=4,top_k=1),reranker=FakeReranker())
        expected=engine.chunks[0].id
        self.assertNotEqual(engine.retrieve("registration")[0][0].id,expected)

    def test_known_answer_and_grounding(self):
        result=self.engine.answer("How much does a monthly shuttle pass cost?")
        self.assertFalse(result["abstained"])
        self.assertIn("300 credits",result["answer"])
        self.assertIn("[1]",result["answer"])
        allowed={s.id for c,_ in self.engine.retrieve(result["question"]) for s in c.sentences}
        for claim in result["claims"]:
            self.assertIn(claim["source_id"],allowed)
            self.assertEqual(claim["text"],self.engine.by_id[claim["source_id"]].text)

    def test_unrelated_question_abstains(self):
        result=self.engine.answer("Which galaxy contains Andromeda?")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["claims"],[])

    def test_multidocument(self):
        result=self.engine.answer("What does a replacement student identity card cost, and what does a sealed paper transcript cost?")
        self.assertIn("150 credits",result["answer"])
        self.assertIn("200 credits",result["answer"])
        self.assertGreaterEqual(len({c["doc_id"] for c in result["claims"]}),2)

    def test_input_validation(self):
        for q in ("", "  ", "x"*501):
            with self.assertRaises(ValueError):
                self.engine.answer(q)
        with self.assertRaises(ValueError):
            Config(top_k=0)

    def test_fact_matching(self):
        self.assertFalse(fact_present("75 percent","175 percent"))
        self.assertTrue(fact_present("75 percent","At least 75 percent."))

    def test_evaluation_denominators(self):
        benchmark=json.loads(BENCHMARK.read_text())
        rows=[r for r in benchmark if r["split"]=="test"]
        summary,details=evaluate(Config(),rows)
        self.assertEqual(summary["questions"],30)
        self.assertEqual(summary["answerable_questions"],24)
        self.assertEqual(summary["unanswerable_questions"],6)
        self.assertEqual(summary["verbatim_faithfulness"],1.0)
        self.assertEqual(len(details),30)

    def test_synthetic_evaluation_metrics(self):
        rows=json.loads(SYNTHETIC.read_text())
        summary,details=evaluate(Config(),rows)
        self.assertEqual(summary["questions"],12)
        self.assertEqual(
            {row["type"] for row in rows},
            {"direct","paraphrase","unanswerable","ambiguous","adversarial","exception","multi-document"},
        )
        self.assertTrue(all(detail["latency_ms"] >= 0 for detail in details))
        self.assertTrue(all(detail["semantic_faithfulness"] is None for detail in details))
        self.assertIsNone(summary["semantic_faithfulness"])

    def test_llm_mock_good_and_invalid_quote(self):
        question="How much does a monthly shuttle pass cost?"
        source=next(s for c,_ in self.engine.retrieve(question) for s in c.sentences if "300 credits" in s.text)
        def mock_response(quote):
            message={"claims":[{"text":"A monthly shuttle pass costs 300 credits.","source_id":source.id,"quote":quote}]}
            data={"choices":[{"message":{"content":json.dumps(message)}}]}
            return io.BytesIO(json.dumps(data).encode())
        with patch("urllib.request.urlopen",return_value=mock_response(source.text)):
            output=generate(self.engine,question,"http://localhost:9999/mock","mock")
            self.assertEqual(output["mode"],"llm")
            self.assertEqual(output["claims"][0]["quote"],source.text)
        with patch("urllib.request.urlopen",return_value=mock_response("Invented quote")):
            with self.assertRaises(RuntimeError):
                generate(self.engine,question,"http://localhost:9999/mock","mock")

    def test_gemini_and_ollama_response_adapters(self):
        question="How much does a monthly shuttle pass cost?"
        source=next(s for c,_ in self.engine.retrieve(question) for s in c.sentences if "300 credits" in s.text)
        claims={"claims":[{"text":"A monthly shuttle pass costs 300 credits.","source_id":source.id,"quote":source.text}]}
        gemini={"candidates":[{"content":{"parts":[{"text":json.dumps(claims)}]}}]}
        with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(gemini).encode())):
            output=generate(
                self.engine,
                question,
                "https://example.invalid/generate",
                "gemini-test",
                api_key="test-key",
                provider="gemini",
            )
            self.assertEqual(output["provider"],"gemini")
            self.assertEqual(output["claims"][0]["source_id"],source.id)
        ollama={"message":{"content":json.dumps(claims)}}
        with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(ollama).encode())):
            output=generate(
                self.engine,
                question,
                "http://127.0.0.1:11434/api/chat",
                "ollama-test",
                provider="ollama",
            )
            self.assertEqual(output["provider"],"ollama")

    def test_generation_failure_falls_back_to_extractive(self):
        question="How much does a monthly shuttle pass cost?"
        env={
            "RAG_LLM_PROVIDER":"ollama",
            "RAG_LLM_MODEL":"ollama-test",
            "RAG_LLM_ENDPOINT":"http://127.0.0.1:11434/api/chat",
        }
        with patch.dict(os.environ,env,clear=False), patch(
            "raglab.generator.generate",
            side_effect=RuntimeError("invalid response"),
        ):
            output=generate_from_env(self.engine,question)
        self.assertEqual(output["mode"],"extractive_fallback")
        self.assertTrue(output["fallback"])
        self.assertFalse(output["abstained"])

if __name__=="__main__":
    unittest.main()
