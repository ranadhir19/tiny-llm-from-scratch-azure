"""Unit tests (stdlib unittest; run: python3 -m unittest discover tests).

Fast, CPU-only, no downloads. Covers the tokenizer round-trip, the model
parameter band, the battery scorers, and the safe arithmetic evaluator.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import safe_eval_expr
from model.transformer import ModelConfig, TinyDecoder, count_parameters
from tokenizer.bpe import ByteBPE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TokenizerTest(unittest.TestCase):
    def test_round_trip(self):
        text = "the quick brown fox jumps over the lazy dog. " * 30
        tok = ByteBPE().train(text, vocab_size=400)
        s = "the lazy dog jumps."
        self.assertEqual(tok.decode(tok.encode(s)), s)


class ModelTest(unittest.TestCase):
    def test_param_band(self):
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "model", "config.json"))))
        n = count_parameters(TinyDecoder(cfg))
        self.assertTrue(5_000_000 <= n <= 25_000_000, n)
        self.assertEqual(n, 15_741_696)


class ScorerTest(unittest.TestCase):
    def test_scorers(self):
        sys.path.insert(0, os.path.join(ROOT, "battery"))
        from eval_battery import score_item
        self.assertTrue(score_item({"scorer": "contains_all", "expected": ["paris"]}, "Paris."))
        self.assertFalse(score_item({"scorer": "contains_all", "expected": ["paris"]}, "London."))
        self.assertTrue(score_item({"scorer": "tool_call", "expected": 12},
                                   'CALL calculator {"expression": "7 + 5"}'))
        self.assertFalse(score_item({"scorer": "tool_call", "expected": 13},
                                    'CALL calculator {"expression": "7 + 5"}'))

    def test_safe_eval(self):
        self.assertEqual(safe_eval_expr("2 * (3 + 4)"), 14.0)
        with self.assertRaises(ValueError):
            safe_eval_expr("__import__('os')")


if __name__ == "__main__":
    unittest.main()
