"""f1_probe per-prompt failure handling, ladder prompt distinctness."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from tools.fanout import f1_probe, ladder


class FakeTok:
    def encode(self, text, add_special_tokens=True):
        return text.split()


class LadderPrompts(unittest.TestCase):
    def test_no_shared_prefix_across_rungs_or_indices(self):
        tok = FakeTok()
        texts = [ladder.build_prompt(tok, t, i)[0] for t in (500, 900) for i in range(3)]
        heads = {x[:40] for x in texts}
        self.assertEqual(len(heads), len(texts))


class F1Failures(unittest.TestCase):
    PROMPTS = [
        {"id": "p1", "kind": "negative", "files": [], "text": "hello"},
        {"id": "p2", "kind": "negative", "files": [], "text": "hi"},
        {"id": "p3", "kind": "negative", "files": [], "text": "yo"},
    ]

    def _run(self, side_effect):
        with patch.object(f1_probe, "build_variant", return_value=("sys", [])), \
             patch.object(f1_probe, "_post", side_effect=side_effect):
            return f1_probe.run_batch("v", "s", {}, self.PROMPTS)

    def test_bad_response_does_not_kill_batch_and_is_not_clean(self):
        ok = (200, {"choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}]})
        batch = self._run([ok, (500, {"error": "x"}), ValueError("not json")])
        r = batch["records"]
        self.assertEqual(len(r), 3)
        self.assertFalse(r[0]["failed"])
        self.assertTrue(r[1]["failed"])
        self.assertTrue(r[2]["failed"])
        s = f1_probe.summarize(batch)
        self.assertEqual(s["n_neg"], 1)
        self.assertEqual(s["n_failed"], 2)
        self.assertFalse(s["valid"])
        self.assertFalse(f1_probe.passes(s))

    def test_prompt_text_preserved(self):
        ok = (200, {"choices": [{"message": {"content": "reply"}, "finish_reason": "stop"}]})
        batch = self._run([ok, ok, ok])
        self.assertEqual(batch["records"][0]["prompt"], "hello")
        self.assertEqual(batch["records"][0]["text"], "reply")


if __name__ == "__main__":
    unittest.main()
