"""Official Search-R1 rollout action parsing, truncation, and stopping criteria.

Matches upstream `search_r1/llm_agent/generation.py` semantics:
  1. `</search>` takes precedence over `</answer>` during turn truncation.
  2. `ACTION_RE` extracts the first `<search>` or `<answer>` span.
  3. Invalid actions append `INVALID_ACTION_MSG` and continue the rollout loop.
  4. Retrieved passages are formatted as `<information>...</information>` and
     truncated to `max_obs_length` tokens.
  5. `StopOnMarkerOrEos` halts batch decoding as soon as every sequence emits
     `</search>`, `</answer>`, or EOS (2.5-5x faster than fixed 500-token decoding).
"""

from __future__ import annotations

import re
from typing import Sequence

import torch
import transformers

INVALID_ACTION_MSG = (
    "\nMy previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between "
    "<answer> and </answer>. Let me try again.\n"
)

ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)


def truncate_response(response: str) -> str:
    """Truncate generated text following generation.py:61 (</search> > </answer>)."""
    if "</search>" in response:
        return response.split("</search>")[0] + "</search>"
    if "</answer>" in response:
        return response.split("</answer>")[0] + "</answer>"
    return response


def parse_action(response: str) -> tuple[str | None, str]:
    """Extract the first valid (action, content) pair from truncated text."""
    match = ACTION_RE.search(response)
    if match:
        return match.group(1), match.group(2).strip()
    return None, ""


def format_documents(doc_list: Sequence[str]) -> str:
    """Format retrieved passages matching Search-R1 `_passages2string`."""
    parts = []
    for idx, content in enumerate(doc_list, 1):
        title = content.split("\n")[0]
        body = "\n".join(content.split("\n")[1:])
        parts.append(f"Doc {idx}(Title: {title}) {body}\n")
    return "".join(parts)


def build_observation(tokenizer, doc_list: Sequence[str], max_obs_length: int = 500) -> str:
    """Wrap formatted documents in <information> tags and truncate by token budget."""
    text = f"\n\n<information>{format_documents(doc_list)}</information>\n\n"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_obs_length:
        text = tokenizer.decode(ids[:max_obs_length], skip_special_tokens=True)
    return text


class StopOnMarkerOrEos(transformers.StoppingCriteria):
    """Stop batched generation once all rows reach </search>, </answer>, or EOS."""

    def __init__(self, tokenizer, window: int = 12):
        self.tok = tokenizer
        self.window = int(window)
        self.eos = tokenizer.eos_token_id
        self.seen: torch.Tensor | None = None
        self.last_len: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        seq_len = input_ids.shape[1]
        if (
            self.seen is None
            or self.last_len is None
            or seq_len <= self.last_len
            or input_ids.shape[0] != self.seen.shape[0]
        ):
            self.seen = torch.zeros(input_ids.shape[0], dtype=torch.bool)
        self.last_len = seq_len

        tail = input_ids[:, -self.window :].cpu().tolist()
        for idx, ids in enumerate(tail):
            if not self.seen[idx]:
                text = self.tok.decode(ids, skip_special_tokens=True)
                if "</search>" in text or "</answer>" in text:
                    self.seen[idx] = True
        if self.eos is not None:
            self.seen |= input_ids[:, -1].cpu() == self.eos
        return bool(self.seen.all())
