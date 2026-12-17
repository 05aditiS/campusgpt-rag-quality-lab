import io
import json
import unittest
from unittest.mock import patch
from raglab.corpus import load_corpus, make_chunks
from raglab.engine import Engine, Config
from raglab.generator import generate
from evaluate import evaluate, fact_present, BENCHMARK

class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_corpus(self):
        docs=load_corpus()
        self.assertGreaterEqual(len(docs),20)
        self.assertEqual(sum(len(x) for x in docs.values()),144)
        self.assertEqual(sum(len(c.sentences) for c in make_chunks(docs,2)),144)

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

if __name__=="__main__":
    unittest.main()
