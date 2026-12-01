"""Protocol parity tests verifying alignment with upstream Search-R1 semantics."""

from __future__ import annotations

import re
import unittest

import torch

from evaluation.metrics import em_check, f1_check, normalize_answer, official_extract
from inference.protocol import (
    INVALID_ACTION_MSG,
    StopOnMarkerOrEos,
    build_observation,
    parse_action,
    truncate_response,
)

PROMPT_TAIL = (
    "You can search as many times as your want. If you find no further "
    "external knowledge needed, you can directly provide the answer inside "
    "<answer> and </answer>, without detailed illustrations. For example, "
    "<answer> Beijing </answer>. Question: who won? \n"
)


class _DummyTokenizer:
    eos_token_id = 2

    def __init__(self):
        self._vocab = {"a": 10, "</search>": 11, "</answer>": 12, "hi": 13}
        self._inv = {v: k for k, v in self._vocab.items()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self._inv.get(int(i), str(int(i))) for i in ids)

    def __call__(self, text, add_special_tokens=False):
        tokens = text.split()
        return {"input_ids": list(range(len(tokens)))}


class ProtocolAlignmentTests(unittest.TestCase):
    def test_search_takes_precedence_over_answer_in_truncation(self) -> None:
        raw = "<answer> Paris </answer> wait <search> verify Paris </search> trailing"
        truncated = truncate_response(raw)
        self.assertEqual(truncated, "<answer> Paris </answer> wait <search> verify Paris </search>")
        # First matching tag in truncated response is <answer> Paris </answer>
        action, content = parse_action(truncated)
        self.assertEqual((action, content), ("answer", "Paris"))

    def test_truncation_strips_post_search_hallucinations(self) -> None:
        raw = "<think> Need lookup. </think> <search> 1900 cup </search> <information> fake </information>"
        truncated = truncate_response(raw)
        self.assertEqual(truncated, "<think> Need lookup. </think> <search> 1900 cup </search>")
        self.assertEqual(parse_action(truncated), ("search", "1900 cup"))

    def test_invalid_action_message_matches_upstream(self) -> None:
        expected = (
            "\nMy previous action is invalid. If I want to search, I should put the "
            "query between <search> and </search>. If I want to give the final answer, "
            "I should put the answer between <answer> and </answer>. Let me try again.\n"
        )
        self.assertEqual(INVALID_ACTION_MSG, expected)

    def test_official_extract_and_em_normalization(self) -> None:
        self.assertIsNone(official_extract("<answer> Paris </answer>"))
        self.assertEqual(official_extract(PROMPT_TAIL + "no tags here"), "Beijing")
        self.assertEqual(official_extract(PROMPT_TAIL + "<answer> Paris </answer>"), "Paris")
        self.assertEqual(em_check("The Paris, France!", ["paris france"]), 1.0)
        self.assertAlmostEqual(f1_check("Paris France", ["Paris"]), 2 / 3, places=5)
        self.assertEqual(normalize_answer("An Apple, Inc."), "apple inc")

    def test_stop_on_marker_or_eos(self) -> None:
        tok = _DummyTokenizer()
        criteria = StopOnMarkerOrEos(tok, window=4)
        # Row 0 emits </search>, row 1 does not yet
        step1 = torch.tensor([[10, 11], [10, 13]])
        self.assertFalse(criteria(step1, torch.zeros((2, 20))))
        # Row 1 emits EOS
        step2 = torch.tensor([[10, 11, 13], [10, 13, 2]])
        self.assertTrue(criteria(step2, torch.zeros((2, 20))))

    def test_observation_token_truncation(self) -> None:
        tok = _DummyTokenizer()
        obs = build_observation(tok, ["Title\n" + " ".join(["word"] * 20)], max_obs_length=5)
        self.assertTrue(obs.startswith("0 1 2 3 4") or len(obs.split()) <= 5)


if __name__ == "__main__":
    unittest.main()
