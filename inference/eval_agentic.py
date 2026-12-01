#!/usr/bin/env python3
"""Protocol-aligned multi-turn evaluation loop for Search-R1 on 8 GB GPUs.

Supports YAML config files (`--config`) and CLI overrides, HTTP retrieval via
`retrieval.retrieval_service` (`--retriever-url`), or standalone local E5
memmap retrieval (`--dense-index`, `--dense-model`, `--corpus`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import requests
import torch
import transformers
import yaml

from evaluation.metrics import em_check, f1_check, official_extract
from inference.protocol import (
    INVALID_ACTION_MSG,
    StopOnMarkerOrEos,
    build_observation,
    parse_action,
    truncate_response,
)
from inference.quantization import load_generator
from retrieval.corpus_store import CorpusStore
from retrieval.memmap_search import MemmapFlatSearch

DEFAULT_BATCH_TABLE = [(700, 32), (1200, 16), (2000, 10), (10**9, 6)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_batch_table(spec: str) -> list[tuple[int, int]]:
    return sorted((int(a), int(b)) for a, b in (p.split(":") for p in spec.split(",")))


def batch_for_len(length: int, table: list[tuple[int, int]] | None = None) -> int:
    entries = table or DEFAULT_BATCH_TABLE
    for limit, batch_size in entries:
        if length <= limit:
            return batch_size
    return entries[-1][1]


def load_yaml_defaults(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    model = cfg.get("model", {})
    data = cfg.get("data", {})
    rollout = cfg.get("rollout", {})
    batching = cfg.get("batching", {})
    retrieval = cfg.get("retrieval", {})
    defaults = {
        "model": model.get("path"),
        "precision": model.get("precision"),
        "data": data.get("test_parquet"),
        "rows_jsonl": data.get("rows_jsonl"),
        "split": data.get("split"),
        "limit": data.get("limit"),
        "max_turns": rollout.get("max_turns"),
        "max_new_tokens": rollout.get("max_new_tokens"),
        "max_obs_length": rollout.get("max_obs_length"),
        "temperature": rollout.get("temperature"),
        "top_p": rollout.get("top_p"),
        "seed": rollout.get("seed"),
        "early_stop": rollout.get("early_stop_on_marker"),
        "adaptive_batch": batching.get("adaptive"),
        "batch_table": batching.get("batch_table"),
        "batch_cap": batching.get("batch_cap"),
        "retriever_url": retrieval.get("url"),
        "topk": retrieval.get("topk"),
        "retrieval_depth": retrieval.get("retrieval_depth"),
        "cross_turn_dedup": retrieval.get("cross_turn_dedup"),
    }
    return {k: v for k, v in defaults.items() if v is not None}


@torch.no_grad()
def encode_e5_queries(tok, model, texts: list[str], batch_size: int = 256) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    embs = []
    try:
        for i in range(0, len(texts), batch_size):
            enc = tok(
                [f"query: {t}" for t in texts[i : i + batch_size]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, return_dict=True)
            mask = enc["attention_mask"][..., None].bool()
            pooled = (
                out.last_hidden_state.masked_fill(~mask, 0.0).sum(1)
                / enc["attention_mask"].sum(1)[:, None]
            )
            embs.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
    finally:
        if device == "cuda":
            model.to("cpu")
            torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0).astype(np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)

    ap = argparse.ArgumentParser(description="Search-R1 protocol-aligned multi-turn evaluation.")
    ap.add_argument("--config", default=None, help="Optional YAML evaluation config.")
    ap.add_argument("--model", default=None)
    ap.add_argument("--precision", default="4bit", choices=["4bit", "8bit", "bf16"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--rows-jsonl", default=None)
    ap.add_argument("--split", choices=["all", "development", "holdout"], default="all")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batch-long", type=int, default=16)
    ap.add_argument("--adaptive-batch", action="store_true", default=True)
    ap.add_argument("--no-adaptive-batch", dest="adaptive_batch", action="store_false")
    ap.add_argument("--batch-cap", type=int, default=None)
    ap.add_argument("--batch-table", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=500)
    ap.add_argument("--max-obs-length", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--early-stop", action="store_true", default=True)
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    ap.add_argument("--retriever-url", default=None)
    ap.add_argument("--retrieval-depth", type=int, default=None)
    ap.add_argument("--cross-turn-dedup", action="store_true", default=False)
    # Local standalone E5 fallback options when --retriever-url is omitted
    ap.add_argument("--dense-index", default=None)
    ap.add_argument("--dense-model", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--offsets", default=None)
    ap.add_argument("--num-docs", type=int, default=21015324)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-raw", default=None)

    ap.set_defaults(**load_yaml_defaults(known.config))
    args = ap.parse_args(argv)
    if not args.model or not args.data:
        ap.error("--model and --data (via CLI or --config) are required")
    if not args.retriever_url and not (args.dense_index and args.dense_model and args.corpus and args.offsets):
        ap.error("Provide --retriever-url or local (--dense-index, --dense-model, --corpus, --offsets)")
    return args


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    df = pd.read_parquet(args.data)

    selected_row_indices = None
    if args.rows_jsonl:
        with open(args.rows_jsonl, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        if args.split != "all":
            rows = [r for r in rows if r["split"] == args.split]
        rows.sort(key=lambda r: int(r["row_index"]))
        if args.limit and args.limit > 0:
            rows = rows[: args.limit]
        selected_row_indices = [int(r["row_index"]) for r in rows]
        df = df.iloc[selected_row_indices].reset_index(drop=True)
    elif args.limit:
        df = df.head(args.limit)

    questions = df["question"].tolist()
    golds = [list(map(str, g)) for g in df["golden_answers"].tolist()]
    n = len(questions)
    log(
        f"Evaluating {n:,} questions | model={os.path.basename(args.model)} | "
        f"precision={args.precision} | topk={args.topk} | max_turns={args.max_turns}"
    )

    gen_tok, gen_model = load_generator(args.model, args.precision)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    enc_tok = enc_model = store = searcher = None
    if not args.retriever_url:
        enc_tok = transformers.AutoTokenizer.from_pretrained(args.dense_model)
        enc_model = transformers.AutoModel.from_pretrained(args.dense_model).eval()
        store = CorpusStore(args.corpus, args.offsets)
        searcher = MemmapFlatSearch(args.dense_index, args.num_docs, device=device)

    prompts = [
        gen_tok.apply_chat_template(
            [{"role": "user", "content": p[0]["content"]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for p in df["prompt"]
    ]
    init_prompts = list(prompts)

    done = np.zeros(n, dtype=bool)
    answers: list[str | None] = [None] * n
    turns_used = np.zeros(n, dtype=int)
    gen_accum = [""] * n
    search_calls = np.zeros(n, dtype=int)
    retrieval_seconds = np.zeros(n, dtype=float)
    input_tokens = np.zeros(n, dtype=np.int64)
    generated_tokens = np.zeros(n, dtype=np.int64)
    illegal_action_count = np.zeros(n, dtype=np.int64)
    seen_doc_ids: list[set[str]] = [set() for _ in range(n)]
    raw_dump = [] if args.dump_raw else None

    total_new = 0
    t_all = time.time()
    max_steps = args.max_turns + 1  # Official generation.py runs max_turns + 1 final step
    batch_table = parse_batch_table(args.batch_table) if args.batch_table else None

    for step in range(max_steps):
        active = np.where(~done)[0]
        if len(active) == 0:
            break
        final_step = step == args.max_turns
        log(f"--- Step {step + 1}/{max_steps}: {len(active):,} active" + (" [final no-search]" if final_step else "") + " ---")

        if args.adaptive_batch:
            lens = np.array([len(gen_tok(p)["input_ids"]) for p in prompts])
            bs_of = {int(j): batch_for_len(int(lens[j]), batch_table) for j in active}
            if args.batch_cap:
                bs_of = {j: min(b, args.batch_cap) for j, b in bs_of.items()}
            groups: dict[int, list[int]] = {}
            for j in active:
                groups.setdefault(bs_of[int(j)], []).append(int(j))
            plan = sorted(groups.items())
        else:
            bs = args.batch if step == 0 else args.batch_long
            plan = [(bs, list(map(int, active)))]

        todo = [(b, group[i : i + b]) for b, group in plan for i in range(0, len(group), b)]
        outputs: dict[int, str] = {}
        for _, idxs in todo:
            input_lens = [len(gen_tok(prompts[j], add_special_tokens=False)["input_ids"]) for j in idxs]
            enc = gen_tok([prompts[j] for j in idxs], padding=True, return_tensors="pt").to(device)
            stop = (
                transformers.StoppingCriteriaList([StopOnMarkerOrEos(gen_tok)])
                if args.early_stop
                else None
            )
            with torch.no_grad():
                out = gen_model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    stopping_criteria=stop,
                    do_sample=args.temperature > 0,
                    temperature=max(args.temperature, 1e-5),
                    top_p=args.top_p,
                    pad_token_id=gen_tok.eos_token_id,
                )
            new_tokens = out.shape[1] - enc["input_ids"].shape[1]
            total_new += new_tokens * len(idxs)
            texts = gen_tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for pos, (j, txt) in enumerate(zip(idxs, texts)):
                outputs[j] = txt
                input_tokens[j] += input_lens[pos]
                generated_tokens[j] += len(gen_tok(txt, add_special_tokens=False)["input_ids"])
            del enc, out
            if device == "cuda":
                torch.cuda.empty_cache()

        need_q: list[str] = []
        need_idx: list[int] = []
        retry_idx: list[int] = []
        trunc: dict[int, str] = {}
        for j in active:
            j = int(j)
            resp = truncate_response(outputs[j])
            trunc[j] = resp
            gen_accum[j] += resp
            if raw_dump is not None:
                raw_dump.append({"id": str(df.iloc[j]["id"]), "turn": step + 1, "raw": resp[:2000]})
            action, content = parse_action(resp)
            if action == "answer":
                done[j] = True
                answers[j] = content
                turns_used[j] = step + 1
            elif action == "search":
                need_q.append(content)
                need_idx.append(j)
            else:
                retry_idx.append(j)
                illegal_action_count[j] += 1

        info_by_idx: dict[int, str] = {}
        request_topk = args.retrieval_depth or args.topk
        if need_q and not final_step:
            ret_started = time.time()
            if args.retriever_url:
                resp = requests.post(
                    args.retriever_url,
                    json={"queries": need_q, "topk": request_topk, "return_scores": True},
                    timeout=3600,
                )
                resp.raise_for_status()
                rows = resp.json()["result"]
                for r, j in enumerate(need_idx):
                    docs = []
                    for item in rows[r]:
                        doc = item.get("document", item) if isinstance(item, dict) else item
                        doc_id = str(doc.get("id", "")) if isinstance(doc, dict) else ""
                        text = str(doc["contents"]) if isinstance(doc, dict) else str(doc)
                        if args.cross_turn_dedup and doc_id and doc_id in seen_doc_ids[j]:
                            continue
                        if len(docs) < args.topk:
                            docs.append(text)
                            if doc_id:
                                seen_doc_ids[j].add(doc_id)
                    info_by_idx[j] = build_observation(gen_tok, docs, args.max_obs_length)
            else:
                assert enc_tok is not None and enc_model is not None and searcher is not None and store is not None
                q_emb = encode_e5_queries(enc_tok, enc_model, need_q)
                _, ix = searcher.search(q_emb, topk=request_topk, budget_gb=1.8, verbose=False)
                for r, j in enumerate(need_idx):
                    docs = []
                    for c in range(request_topk):
                        doc_id = str(int(ix[r, c]))
                        if args.cross_turn_dedup and doc_id in seen_doc_ids[j]:
                            continue
                        if len(docs) < args.topk:
                            docs.append(store.get(int(doc_id)).contents)
                            seen_doc_ids[j].add(doc_id)
                    info_by_idx[j] = build_observation(gen_tok, docs, args.max_obs_length)
            elapsed = time.time() - ret_started
            for j in need_idx:
                search_calls[j] += 1
                retrieval_seconds[j] += elapsed / max(len(need_idx), 1)
        elif need_q and final_step:
            for j in need_idx:
                info_by_idx[j] = build_observation(gen_tok, [], args.max_obs_length)

        for j in active:
            j = int(j)
            if done[j]:
                continue
            prompts[j] += trunc[j]
            if j in info_by_idx:
                prompts[j] += info_by_idx[j]
            elif j in retry_idx:
                prompts[j] += INVALID_ACTION_MSG

    if store is not None:
        store.close()

    dt = time.time() - t_all
    answer_missing_raw = [answers[j] is None for j in range(n)]
    for j in range(n):
        if answers[j] is None:
            answers[j] = official_extract(init_prompts[j] + gen_accum[j])
    ems = [em_check(answers[j] or "", golds[j]) for j in range(n)]
    f1s = [f1_check(answers[j] or "", golds[j]) for j in range(n)]

    log(
        f"EM={np.mean(ems) * 100:.2f}% ({int(np.sum(ems))}/{n}) | "
        f"F1={np.mean(f1s) * 100:.2f}% | "
        f"Throughput={total_new / max(dt, 1e-9):,.0f} tok/s"
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for j in range(n):
                handle.write(
                    json.dumps(
                        {
                            "row_index": selected_row_indices[j] if selected_row_indices else j,
                            "id": df.iloc[j]["id"],
                            "question": questions[j],
                            "golden": golds[j],
                            "pred": answers[j],
                            "em": ems[j],
                            "f1": f1s[j],
                            "turns_used": int(turns_used[j]),
                            "search_calls": int(search_calls[j]),
                            "retrieval_seconds": float(retrieval_seconds[j]),
                            "input_tokens": int(input_tokens[j]),
                            "generated_tokens": int(generated_tokens[j]),
                            "illegal_action_count": int(illegal_action_count[j]),
                            "no_answer": not bool(answers[j]),
                            "answer_missing_before_fallback": bool(answer_missing_raw[j]),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    if raw_dump is not None and args.dump_raw:
        with open(args.dump_raw, "w", encoding="utf-8") as handle:
            for row in raw_dump:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
