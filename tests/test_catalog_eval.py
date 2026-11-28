import unittest
from unittest.mock import MagicMock as Mock

from src.catalog_eval import METRICS, MODES, answer, build_dataset, compare, metric_values, read_inputs, rerank


class CatalogEvaluationTest(unittest.TestCase):
    def test_official_catalog_and_golden_evidence(self):
        products, cases = read_inputs()
        self.assertEqual(len(products), 1000)
        self.assertEqual(len(cases), 9)
        self.assertEqual({case["type"] for case in cases}, {"exact_keyword", "single_hop", "multi_hop"})
        self.assertTrue(all(case["reference"] for case in cases))

    def test_answer_and_judge_use_same_post_rerank_contexts(self):
        client = Mock()
        client.chat.completions.create.return_value.choices[0].message.content = '{"ids":["b","invented","b"]}'
        bodies = {"a": "one", "b": "two"}
        ids = rerank(client, "model", "q", ["a", "b"], bodies, 2)
        self.assertEqual(ids, ["b", "a"])
        client.chat.completions.create.return_value.choices[0].message.content = '{"answer":"test"}'
        response, contexts = answer(client, "model", "q", ids, bodies)
        factory = Mock()
        build_dataset([{"question": "q", "answer": response, "contexts": contexts, "reference": "expected"}], factory)
        data = factory.from_dict.call_args.args[0]
        self.assertEqual(data["retrieved_contexts"], [["two", "one"]])
        self.assertNotIn("expected", client.chat.completions.create.call_args.kwargs["messages"][1]["content"])

    def test_missing_not_zero_and_no_inflated_deltas(self):
        scores = dict.fromkeys(METRICS, 0.7)
        missing = dict(scores, faithfulness=metric_values({"faithfulness": float("nan")})["faithfulness"])
        rows = {MODES[0]: [{"id": "q1", "metrics": scores}], MODES[1]: [{"id": "q1", "metrics": missing}]}
        output = compare(rows)
        self.assertEqual(output["missing_ids"], ["q1"])
        self.assertIsNone(output["regression_passed"])
        self.assertTrue(all(value is None for value in output["delta"].values()))

    def test_real_decline_is_reported_as_regression(self):
        scores = dict.fromkeys(METRICS, 0.9)
        rows = {MODES[0]: [{"id": "q1", "metrics": scores}],
                MODES[1]: [{"id": "q1", "metrics": dict(scores, context_recall=0.5)}]}
        output = compare(rows)
        self.assertTrue(output["complete"])
        self.assertFalse(output["regression_passed"])
        self.assertEqual(output["delta"]["context_recall"], -0.4)
        self.assertEqual(output["diagnostics"][MODES[1]]["q1"][0]["type"], "RETRIEVAL_FAILURE")
