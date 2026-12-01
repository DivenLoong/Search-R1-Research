"""Pointwise cross-encoder and causal-LM reranker adapters for Search-R1."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


def yes_no_probability(logits: torch.Tensor, yes_token_id: int, no_token_id: int) -> torch.Tensor:
    """Compute normalized P(yes | yes, no) from next-token logits."""
    pairs = torch.stack((logits[:, yes_token_id], logits[:, no_token_id]), dim=-1)
    return torch.softmax(pairs.float(), dim=-1)[:, 0]


class BaseCrossEncoder:
    """Base pointwise reranker preserving original retrieval rank on score ties."""

    def __init__(self, model: Any, batch_size: int = 32, device: str = "cuda"):
        self.model = model
        self.batch_size = int(batch_size)
        self.device = device
        if hasattr(self.model, "to"):
            self.model.to(device)

    @staticmethod
    def _passage_to_string(doc_item: dict[str, Any]) -> str:
        content = doc_item["contents"] if "document" not in doc_item else doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        return f"(Title: {title}) {text}"

    def rerank(self, queries: list[str], documents: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        """Score query-document pairs and return per-query ranked candidate dicts."""
        if len(queries) != len(documents):
            raise ValueError("queries and documents must have identical length")

        pairs: list[tuple[str, str]] = []
        owner_query: list[int] = []
        original_position: list[int] = []
        for qid, (query, query_documents) in enumerate(zip(queries, documents)):
            for position, doc_item in enumerate(query_documents):
                pairs.append((query, self._passage_to_string(doc_item)))
                owner_query.append(qid)
                original_position.append(position)

        scores = self._predict(pairs) if pairs else []
        if len(scores) != len(pairs):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(pairs)} pairs")

        grouped: list[list[dict[str, Any]]] = [[] for _ in queries]
        for qid, position, score in zip(owner_query, original_position, scores):
            grouped[qid].append(
                {
                    "document": documents[qid][position],
                    "score": float(score),
                    "original_position": position,
                }
            )

        return [
            sorted(items, key=lambda item: (-item["score"], item["original_position"]))
            for items in grouped
        ]

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise NotImplementedError


class SentenceTransformerCrossEncoder(BaseCrossEncoder):
    """Adapter for sentence_transformers.CrossEncoder models."""

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        if isinstance(scores, (torch.Tensor, np.ndarray)):
            return scores.tolist()
        return list(scores)

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        batch_size: int = 32,
        device: str = "cuda",
        max_length: int | None = None,
    ) -> SentenceTransformerCrossEncoder:
        from sentence_transformers import CrossEncoder

        model_kwargs = {"max_length": max_length} if max_length is not None else {}
        model = CrossEncoder(model_name_or_path, **model_kwargs)
        return cls(model, batch_size=batch_size, device=device)


class HFSequenceClassificationReranker(BaseCrossEncoder):
    """Cross-encoder adapter for BGE-style sequence classification models (e.g., bge-reranker-v2-m3)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        batch_size: int = 16,
        device: str = "cuda",
        max_length: int = 512,
    ):
        super().__init__(model, batch_size=batch_size, device=device)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    @torch.no_grad()
    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encoded = self.tokenizer(
                [query for query, _ in batch],
                [document for _, document in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.model.device)
            logits = self.model(**encoded).logits
            logits = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            scores.extend(torch.sigmoid(logits.float()).cpu().tolist())
        return scores

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        batch_size: int = 16,
        device: str = "cuda",
        max_length: int = 512,
    ) -> HFSequenceClassificationReranker:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        ).eval()
        return cls(model, tokenizer, batch_size=batch_size, device=device, max_length=max_length)


class Qwen3CausalReranker(BaseCrossEncoder):
    """Pointwise Qwen3-Reranker using official yes/no next-token probability."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        batch_size: int = 16,
        device: str = "cuda",
        max_length: int = 1024,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
    ):
        super().__init__(model, batch_size=batch_size, device=device)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.instruction = instruction
        self.yes_token_id = tokenizer.convert_tokens_to_ids("yes")
        self.no_token_id = tokenizer.convert_tokens_to_ids("no")
        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query "
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = tokenizer.encode(self.suffix, add_special_tokens=False)

    def _format_pair(self, query: str, document: str) -> str:
        return (
            f"<Instruct>: {self.instruction}\n"
            f"<Query>: {query}\n"
            f"<Document>: {document}"
        )

    @torch.no_grad()
    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        max_content_length = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if max_content_length <= 0:
            raise ValueError("max_length is too small for the Qwen3 prompt template")
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            prompts = [self._format_pair(query, document) for query, document in batch]
            content = self.tokenizer(
                prompts,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=max_content_length,
            )
            input_ids = [
                self.prefix_tokens + ids + self.suffix_tokens
                for ids in content["input_ids"]
            ]
            encoded = self.tokenizer.pad(
                {"input_ids": input_ids},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits[:, -1, :]
            scores.extend(yes_no_probability(logits, self.yes_token_id, self.no_token_id).cpu().tolist())
        return scores

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        batch_size: int = 16,
        device: str = "cuda",
        max_length: int = 1024,
        instruction: str | None = None,
    ) -> Qwen3CausalReranker:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            padding_side="left",
        )
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
        }
        if str(device) != "cpu":
            model_kwargs["device_map"] = device
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs).eval()
        kwargs: dict[str, Any] = {}
        if instruction:
            kwargs["instruction"] = instruction
        return cls(
            model,
            tokenizer,
            batch_size=batch_size,
            device=device,
            max_length=max_length,
            **kwargs,
        )


def load_reranker(
    reranker_type: str,
    model_path: str,
    batch_size: int = 8,
    device: str = "cpu",
    max_length: int = 512,
    instruction: str | None = None,
) -> BaseCrossEncoder:
    """Factory for supported reranker backends."""
    if reranker_type == "bge_sequence_classifier":
        return HFSequenceClassificationReranker.load(
            model_path,
            batch_size=batch_size,
            device=device,
            max_length=max_length,
        )
    if reranker_type == "qwen3_causal":
        return Qwen3CausalReranker.load(
            model_path,
            batch_size=batch_size,
            device=device,
            max_length=max_length,
            instruction=instruction,
        )
    if reranker_type == "sentence_transformer":
        return SentenceTransformerCrossEncoder.load(
            model_path,
            batch_size=batch_size,
            device=device,
            max_length=max_length,
        )
    raise ValueError(f"Unsupported reranker_type: {reranker_type}")
