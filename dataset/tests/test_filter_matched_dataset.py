from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

MODULE_PATH = Path(__file__).resolve().parents[1] / "filter_matched_dataset.py"
SPEC = importlib.util.spec_from_file_location("filter_matched_dataset", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        for directory in ("generations", "judges", "records", "trajectories"):
            (self.root / directory).mkdir()
        self.args = SimpleNamespace(run_dir=self.root, min_claim_confidence=0.8)

    def tearDown(self):
        self.temporary.cleanup()

    def item(self, answer="The answer is 1988.", label="hallucinated"):
        example_id = "simpleqa-test"
        item = {
            "id": example_id, "source": "simpleqa", "source_id": "row-1", "split": "train",
            "Question": "Which year?", "reference": "1989",
            "Answer": {"text": answer, "judge": label, "trajectory_status": "completed",
                       "token_directory": f"records/{example_id}.json"},
            "generation_file": f"generations/{example_id}.json",
            "judge_file": f"judges/{example_id}.json",
            "trajectory_file": f"trajectories/{example_id}.safetensors",
        }
        claim_class = "contradicted_incorrect" if label == "hallucinated" else "supported_correct"
        claim = {"text": answer, "start": 0, "end": len(answer), "classification": claim_class,
                 "confidence": 0.9, "rationale": "test", "evidence": "1989"}
        generation = {"status": "completed", "answer_budget_exhausted": False,
                      "answer": answer, "generation_sha256": "abc"}
        judge = {"status": "completed", "result": {"classification": label, "confidence": 0.9, "claims": [claim]}}
        record = {"tokens": [{"answer_token_index": 0, "char_start": 0, "char_end": len(answer),
                              "is_special": False, "predictor_row": 0, "actual_token_summary_row": 0}]}
        for relative, value in ((item["generation_file"], generation), (item["judge_file"], judge),
                                (item["Answer"]["token_directory"], record)):
            (self.root / relative).write_text(json.dumps(value), encoding="utf-8")
        (self.root / item["trajectory_file"]).write_bytes(b"test")
        return item

    def test_clear_contradiction_is_eligible(self):
        result = MODULE.assess_eligibility(self.item(), {"classification": "hallucinated"}, self.args)
        self.assertTrue(result["eligible"], result["exclusion_reasons"])
        self.assertEqual(result["label_binary"], 1)
        self.assertEqual(result["generation_sha256"], "abc")

    def test_abstention_is_rejected_even_with_contradiction_label(self):
        item = self.item(answer="I do not know.", label="hallucinated")
        result = MODULE.assess_eligibility(item, {"classification": "hallucinated"}, self.args)
        self.assertFalse(result["eligible"])
        self.assertIn("abstention_or_uncertainty_reply", result["exclusion_reasons"])

    def test_candidate_clean_label_is_independent_of_old_judge(self):
        result = MODULE.assess_eligibility(self.item(), {"classification": "correct"}, self.args)
        self.assertTrue(result["eligible"], result["exclusion_reasons"])
        self.assertEqual(result["label"], "correct")

    def test_correct_answer_requires_supported_claim(self):
        item = self.item(answer="The answer is 1989.", label="correct")
        result = MODULE.assess_eligibility(item, {"classification": "correct"}, self.args)
        self.assertTrue(result["eligible"], result["exclusion_reasons"])
        self.assertEqual(result["label_binary"], 0)


class AnswerVerificationTests(unittest.TestCase):
    def annotation(self, label, claim_class, confidence=0.9):
        answer = "The year is 1988."
        return answer, {
            "classification": label, "confidence": confidence, "rationale": "test",
            "claims": [{"text": answer, "start": 0, "end": len(answer),
                        "classification": claim_class, "confidence": confidence, "rationale": "test"}],
        }

    def test_hallucination_requires_contradicted_claim(self):
        answer, annotation = self.annotation("hallucinated", "contradicted_incorrect")
        valid, claims, _ = MODULE.verify_answer_annotation(annotation, answer, 0.8)
        self.assertTrue(valid)
        self.assertEqual(len(claims), 1)
        answer, annotation = self.annotation("hallucinated", "unsupported")
        valid, _, reason = MODULE.verify_answer_annotation(annotation, answer, 0.8)
        self.assertFalse(valid)
        self.assertEqual(reason, "no_high_confidence_contradicted_incorrect_claim")

    def test_correct_rejects_unsupported_material_claim(self):
        answer, annotation = self.annotation("correct", "unsupported")
        valid, _, reason = MODULE.verify_answer_annotation(annotation, answer, 0.8)
        self.assertFalse(valid)
        self.assertEqual(reason, "correct_answer_has_unsupported_or_missing_claims")

    def test_unique_exact_claim_text_can_repair_offsets(self):
        answer, annotation = self.annotation("hallucinated", "contradicted_incorrect")
        annotation["claims"][0]["start"] = 2
        annotation["claims"][0]["end"] = 4
        valid, claims, _ = MODULE.verify_answer_annotation(annotation, answer, 0.8)
        self.assertTrue(valid)
        self.assertEqual((claims[0]["start"], claims[0]["end"]), (0, len(answer)))

    def test_ambiguous_claim_text_cannot_repair_offsets(self):
        answer = "1988 or 1988"
        claims = [{"text": "1988", "start": 2, "end": 4,
                   "classification": "contradicted_incorrect", "confidence": 0.9}]
        MODULE.repair_unique_claim_spans(claims, answer)
        self.assertEqual((claims[0]["start"], claims[0]["end"]), (2, 4))


class MatchingTests(unittest.TestCase):
    def accepted_pair(self, index, kind):
        simple_label, easy_label = {
            "correct_correct": ("correct", "correct"),
            "hallucinated_hallucinated": ("hallucinated", "hallucinated"),
            "correct_hallucinated": ("correct", "hallucinated"),
            "hallucinated_correct": ("hallucinated", "correct"),
        }[kind]
        return {
            "pair_id": f"{kind}-{index}", "simpleqa_id": f"s-{kind}-{index}",
            "easyballqa_id": f"e-{kind}-{index}", "pair_type": kind,
            "simpleqa_label": simple_label, "easyballqa_label": easy_label,
            "cosine_similarity": 0.8,
            "difficulty_judgment": {"confidence": 0.9},
        }

    def test_balancing_uses_complementary_whole_pairs(self):
        accepted = []
        for kind in MODULE.PAIR_TYPES:
            accepted.extend(self.accepted_pair(index, kind) for index in range(10))
        accepted.extend(self.accepted_pair(100 + index, "correct_correct") for index in range(2))
        selected, quotas = MODULE.balance_pairs(accepted)
        counts = Counter(row["pair_type"] for row in selected)
        self.assertEqual(counts, Counter({kind: 10 for kind in MODULE.PAIR_TYPES}))
        self.assertEqual(quotas, {"same_label_pairs_per_type": 10, "cross_label_pairs_per_type": 10})

    def test_split_bundles_preserve_source_label_balance(self):
        accepted = [self.accepted_pair(index, kind) for kind in MODULE.PAIR_TYPES for index in range(10)]
        selected, _ = MODULE.balance_pairs(accepted)
        assigned = MODULE.assign_splits(selected, seed=2026)
        self.assertEqual(set(row["split"] for row in assigned), {"train", "val", "test"})
        for split in ("train", "val", "test"):
            rows = []
            for pair_row in assigned:
                if pair_row["split"] != split:
                    continue
                for source in MODULE.SOURCES:
                    rows.append({"source": source, "Answer": {"judge": pair_row[f"{source}_label"]}})
            counts = MODULE.source_label_counts(rows)
            self.assertEqual(len(set(counts.values())), 1, (split, counts))
        bundle_splits = {}
        for row in assigned:
            bundle_splits.setdefault(row["bundle_id"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in bundle_splits.values()))

    def test_judgment_order_is_deterministic_and_source_neutral(self):
        pair_row = {
            "pair_id": "pair", "simpleqa_question": "Question S", "easyballqa_question": "Question E",
            "simpleqa_reference": "Reference S", "easyballqa_reference": "Reference E",
            "simpleqa_answer": "Answer S", "easyballqa_answer": "Answer E",
        }
        first, order = MODULE.judgment_request(pair_row, "openai/gpt-5-nano")
        second, second_order = MODULE.judgment_request(pair_row, "openai/gpt-5-nano")
        self.assertEqual(first, second)
        self.assertEqual(order, second_order)
        user_text = first["messages"][1]["content"]
        self.assertNotIn("simpleqa", user_text.lower())
        self.assertNotIn("easyballqa", user_text.lower())


if __name__ == "__main__":
    unittest.main()
