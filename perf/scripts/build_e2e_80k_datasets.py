#!/usr/bin/env python3
"""Build & record standardized End-to-End 80K mixed-length benchmark datasets.

Two suites covering C8 / C16 / C32 / C64 (NO Prewarm, 100% end-to-end scoring):
  1. `e2e-80k-random` (Pure Random 0% reuse):
       C8=64, C16=160, C32=224, C64=256
  2. `e2e-80k-reuse` (Real-world 55% Agent/Code + 25% Multi-Turn + 15% Shared RAG + 5% One-Shot Cold):
       Progressive working-set staircase for 80G HBM + 32G RAM + 256G 3FS:
         - C8:  32 reusable prefixes + 10 cold (~24 GiB, HBM)          -> 192 total reqs
         - C16: 160 reusable prefixes + 24 cold (~107 GiB, enters 32G) -> 480 total reqs
         - C32: 210 reusable prefixes + 32 cold (~140 GiB, spills 3FS) -> 640 total reqs
         - C64: 240 reusable prefixes + 38 cold (~161 GiB, heavy 3FS)  -> 768 total reqs

All Agent & Multi-Turn `assistant` turns are recorded offline from the real
DeepSeek-V4.1-Flash model (no fabricated or copied assistant text), then frozen
with SHA256 checksums for apples-to-apples reproducible benchmarking.

Workflow:
  # Step 1 (local, ~5s): generate e2e-80k-random + master 240-session recording blueprint
  python build_e2e_80k_datasets.py prepare --corpus <longbench_v2.json> --out-dir datasets/

  # Step 2 (against live model, ~7-9 min): record genuine assistant turns
  python build_e2e_80k_datasets.py record --blueprint datasets/e2e-80k-reuse/master_blueprint.jsonl.gz \
      --out-recorded datasets/e2e-80k-reuse/recorded_turns.jsonl.gz \
      --url http://127.0.0.1:8000 --model ds-v41 --concurrency 24

  # Step 3 (~5s): assemble final frozen e2e-80k-reuse C8/C16/C32/C64 + manifest.json
  python build_e2e_80k_datasets.py finalize --blueprint datasets/e2e-80k-reuse/master_blueprint.jsonl.gz \
      --recorded datasets/e2e-80k-reuse/recorded_turns.jsonl.gz \
      --out-dir datasets/e2e-80k-reuse/
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from build_steady_dataset import (
    CHARS_PER_TOKEN,
    DEFAULT_CORPUS,
    V41_KV_BYTES_PER_TOKEN,
    est_tokens,
    make_unique_prefix,
    sha256_file,
    slice_text_tokens,
)

# 4-tier mixed length distribution calibrated to ~80K mean input tokens
# 0.05*12K + 0.10*24K + 0.15*48K + 0.70*100K = 80.2K
BUCKETS_80K = [
    ("lt16k", 1, 8192, 15360, 2048),      # 1/20 = 5%
    ("16k_32k", 2, 16384, 32768, 2048),   # 2/20 = 10%
    ("32k_64k", 3, 32768, 65536, 1024),   # 3/20 = 15%
    ("64k_128k", 14, 73728, 126976, 512), # 14/20 = 70%
]

RANDOM_LEVELS = [
    (8, 64),
    (16, 160),
    (32, 224),
    (64, 256),
]

# (concurrency, n_reusable_prefixes, total_requests, n_oneshot_cold)
# No Prewarm => Turn 0 of every reusable prefix ALREADY serves as the measured cold arrival,
# so redundant extra one-shot cold requests are set to 0.
REUSE_LEVELS = [
    (8, 32, 192, 0),
    (16, 160, 480, 0),
    (32, 210, 640, 0),
    (64, 240, 768, 0),
]

# Stratified 19-slot pattern for reusable prefixes (95% of total traffic):
# 11 agent + 5 multiturn + 3 rag => 11/19*95%=55.0% agent, 5/19*95%=25.0% multiturn, 3/19*95%=15.0% rag (+5% cold = 100%)
STRATIFIED_KIND_BLOCK_19 = (
    ["agent"] * 11 + ["multiturn"] * 5 + ["rag"] * 3
)


def est_tokens_accurate(text: str) -> int:
    """Estimate tokens accounting for CJK (~0.65 tok/char) vs ASCII/code (~1/3.8 tok/char)."""
    if not text:
        return 0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    ascii_n = len(text) - non_ascii
    return max(1, int(round(ascii_n / CHARS_PER_TOKEN + non_ascii * 0.65)))

AGENT_T0_PROMPTS = [
    "You are a senior systems engineer inspecting the repository/specification above. Identify the top 3 architectural bottlenecks or subtle failure modes, citing exact symbols, sections, or invariants. Be direct and concise.",
    "Act as a code-review & reliability agent analyzing the material above. Outline the core data flow, critical edge cases, and a concrete step-by-step verification plan. Be direct and concise.",
    "Analyze the technical codebase/document above and propose a concrete optimization or refactoring plan covering correctness boundaries, memory/latency trade-offs, and rollback criteria. Be direct and concise.",
]

AGENT_FOLLOWUP_TASKS = [
    "New test/trace observation appended above. Based on your previous analysis and this new evidence, pinpoint the exact root cause and specify the minimal patch or configuration fix. Be concise and concrete.",
    "A follow-up excerpt/log from the same project is appended above. Verify whether it confirms or invalidates your earlier hypothesis, and provide the updated action checklist. Be concise.",
    "Additional implementation details are appended above. Check for any subtle regression, race condition, or edge case against your prior recommendation, and finalize the verification criteria. Be concise.",
    "Another subsystem excerpt is appended above. Cross-check interface compatibility with your previous steps and list the exact acceptance assertions needed before release. Be concise.",
    "Final diagnostic snippet appended above. Synthesize all findings from this investigation into a crisp engineering sign-off summary with concrete pass/fail checks.",
]

MULTITURN_T0_PROMPTS = [
    "Read the full document above carefully. Provide a structured executive synthesis of its core thesis, key quantitative facts, and primary constraints. Be direct and concise.",
    "Analyze the reference material above and summarize the main arguments, timeline/milestones, and open risks with direct citations. Be direct and concise.",
]

MULTITURN_FOLLOWUP_TASKS = [
    "Consider the newly attached excerpt above together with our earlier discussion. Compare any updated claims, numbers, or exceptions against the earlier context and explain their implications clearly.",
    "Building on your previous answer and the additional passage above, extract a clean structured breakdown of dependencies, stakeholders, and unresolved tensions.",
    "Using both the original document and the new material above, evaluate the strongest counterarguments or failure scenarios and suggest concrete mitigations.",
    "Integrate the supplementary section above with everything discussed so far, and produce a concise decision brief highlighting the top actionable takeaways.",
    "Review all prior turns and the final excerpt above to verify factual consistency across the entire document and list any remaining ambiguities.",
]

RAG_QUESTIONS = [
    "From the reference document above, extract all quantitative requirements, thresholds, and operational constraints into a concise bulleted list.",
    "Using the document above, explain the primary causal mechanism or decision framework described, citing specific supporting sections.",
    "Identify the top 5 edge cases, exceptions, or limitations explicitly or implicitly stated in the document above, and explain why each matters.",
    "Compare the competing approaches, entities, or phases discussed in the document above, summarizing their key trade-offs clearly.",
    "Draft a concise technical FAQ (4 key questions and evidence-backed answers) strictly grounded in the document above.",
    "Summarize the core compliance, verification, or validation criteria required by the document above into an actionable checklist.",
    "Highlight any conflicting data points, assumptions, or dependencies in the document above and explain how they affect downstream conclusions.",
]


def percentile(xs: list[int], p: float) -> int:
    if not xs:
        return 0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p / 100.0))))
    return s[idx]


def load_rich_corpus(corpus_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = []
    for idx, item in enumerate(raw):
        ctx = item.get("context", "")
        if not ctx or len(ctx) < 12000:
            continue
        docs.append(
            {
                "idx": idx,
                "id": item.get("_id", f"doc_{idx:04d}"),
                "domain": item.get("domain", "unknown"),
                "sub_domain": item.get("sub_domain", "unknown"),
                "question": item.get("question", "Summarize the key technical points of this document."),
                "context": ctx,
                "est_tokens": est_tokens_accurate(ctx),
            }
        )
    if not docs:
        raise RuntimeError(f"No usable documents loaded from {corpus_path}")
    return docs


def partition_docs_by_kind(docs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    agent_docs = [
        d for d in docs
        if d["domain"] in ("Code Repository Understanding", "Long Structured Data Understanding")
        or d["sub_domain"] in ("Code repo QA", "User guide QA", "Academic")
    ]
    mt_docs = [
        d for d in docs
        if d["domain"] in ("Long-dialogue History Understanding", "Single-Document QA")
        and d["sub_domain"] not in ("Code repo QA",)
    ]
    rag_docs = [
        d for d in docs
        if d["domain"] in ("Multi-Document QA", "Long In-context Learning")
        or d["sub_domain"] in ("Governmental", "Legal", "Financial", "User guide QA")
    ]
    return {
        "agent": agent_docs or docs,
        "multiturn": mt_docs or docs,
        "rag": rag_docs or docs,
        "all": docs,
    }


def make_stratified_bucket_sequence(count: int, rng: random.Random) -> list[tuple[str, int, int, int]]:
    block: list[tuple[str, int, int, int]] = []
    for name, slots, lo, hi, out_max in BUCKETS_80K:
        for _ in range(slots):
            block.append((name, lo, hi, out_max))
    seq: list[tuple[str, int, int, int]] = []
    while len(seq) < count:
        b = list(block)
        rng.shuffle(b)
        seq.extend(b)
    return seq[:count]


def make_stratified_kind_sequence(count: int, rng: random.Random) -> list[str]:
    seq: list[str] = []
    while len(seq) < count:
        b = list(STRATIFIED_KIND_BLOCK_19)
        rng.shuffle(b)
        seq.extend(b)
    return seq[:count]


def slice_text_tokens_accurate(text: str, start_char: int, target_tokens: int) -> str:
    """Slice ~target_tokens starting at start_char, handling CJK density accurately."""
    n = len(text)
    if n == 0:
        return ""
    start_c = start_char % n
    sample = text[start_c : min(n, start_c + 4096)]
    sample_tok = max(1, est_tokens_accurate(sample))
    chars_per_tok = len(sample) / sample_tok if sample else CHARS_PER_TOKEN
    want_chars = max(128, int(round(target_tokens * chars_per_tok)))
    chunk = text[start_c : min(n, start_c + want_chars)]
    if start_c + want_chars < n:
        last_nl = chunk.rfind("\n")
        if last_nl > len(chunk) * 0.85:
            chunk = chunk[:last_nl]
    return chunk


def make_unique_prefix_accurate(
    doc: dict[str, Any],
    doc_uid: str,
    target_tokens: int,
    rng: random.Random,
) -> tuple[str, int]:
    ctx = doc["context"]
    header = (
        f"[Document-Session: {doc_uid} | Domain: {doc['domain']}]\n"
        "You are an expert technical analyst. Read the reference document carefully.\n\n"
    )
    need_toks = max(512, target_tokens - est_tokens_accurate(header))
    pieces = [header]
    remaining = need_toks
    start_c = rng.randint(0, max(0, len(ctx) - 1))
    seg = 0
    while remaining > 0 and seg < 16:
        part = slice_text_tokens_accurate(ctx, start_c, remaining)
        if not part:
            break
        if seg > 0:
            pieces.append(f"\n\n--- [Continued Reference Excerpt {seg} | {doc_uid}] ---\n")
        pieces.append(part)
        got = max(1, est_tokens_accurate(part))
        remaining -= got
        start_c = (start_c + len(part) + 2048) % max(1, len(ctx))
        seg += 1
    full = "".join(pieces)
    return full, est_tokens_accurate(full)


def make_followup_user_text(
    doc: dict[str, Any],
    kind: str,
    turn_idx: int,
    target_tokens: int,
    rng: random.Random,
) -> str:
    start_c = rng.randint(0, max(0, len(doc["context"]) - 1))
    excerpt = slice_text_tokens_accurate(doc["context"], start_c, max(256, target_tokens - 100))
    if kind == "agent":
        task = AGENT_FOLLOWUP_TASKS[(turn_idx - 1) % len(AGENT_FOLLOWUP_TASKS)]
        return (
            f"[Tool Observation / Step {turn_idx} Excerpt]\n"
            f"{excerpt}\n\n"
            f"[Step {turn_idx} Task]\n{task}"
        )
    task = MULTITURN_FOLLOWUP_TASKS[(turn_idx - 1) % len(MULTITURN_FOLLOWUP_TASKS)]
    return (
        f"[Additional Reference Excerpt — Turn {turn_idx}]\n"
        f"{excerpt}\n\n"
        f"[Turn {turn_idx} Follow-up]\n{task}"
    )


def build_random_suite(
    docs: list[dict[str, Any]],
    out_dir: Path,
    model: str,
    seed: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 100)
    manifest: dict[str, Any] = {
        "name": "v41-e2e-80k-random",
        "model": model,
        "seed": seed,
        "mode": "end_to_end_no_prewarm",
        "reuse_target_pct": 0.0,
        "corpus": "LongBench-v2 (503 real docs)",
        "buckets_80k": [
            {"name": b[0], "weight_pct": b[1] * 5, "min_tok": b[2], "max_tok": b[3], "max_tokens_out": b[4]}
            for b in BUCKETS_80K
        ],
        "levels": {},
    }

    for c, n_reqs in RANDOM_LEVELS:
        buckets = make_stratified_bucket_sequence(n_reqs, rng)
        records: list[dict[str, Any]] = []
        in_toks_list: list[int] = []
        out_caps: list[int] = []
        bucket_counts: dict[str, int] = {}

        for i in range(n_reqs):
            bname, lo, hi, out_max = buckets[i]
            target_toks = rng.randint(lo, hi)
            doc = docs[(i * 13 + c * 7) % len(docs)]
            uid = f"e2e80k-rand-c{c}-{i:04d}"
            prefix_text, _ = make_unique_prefix_accurate(doc, uid, target_toks, rng)
            user_text = (
                f"{prefix_text}\n\n[Analysis Request]\n"
                f"{doc['question']}\nProvide a thorough, well-structured answer grounded in the text."
            )
            in_toks = est_tokens_accurate(user_text)
            in_toks_list.append(in_toks)
            out_caps.append(out_max)
            bucket_counts[bname] = bucket_counts.get(bname, 0) + 1
            records.append(
                {
                    "request_id": uid,
                    "session_id": uid,
                    "turn": 0,
                    "depends_on": None,
                    "traffic_kind": "cold_random",
                    "bucket": bname,
                    "domain": doc["domain"],
                    "est_total_input_tokens": in_toks,
                    "est_cached_tokens": 0,
                    "est_non_cached_tokens": in_toks,
                    "body": {
                        "model": model,
                        "messages": [{"role": "user", "content": user_text}],
                        "max_tokens": out_max,
                        "temperature": 0,
                        "stream": True,
                    },
                }
            )

        out_path = out_dir / f"c{c}.requests.jsonl.gz"
        with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=3) as gz:
            for rec in records:
                gz.write(json.dumps(rec, ensure_ascii=False) + "\n")

        total_kv_gib = (sum(in_toks_list) * V41_KV_BYTES_PER_TOKEN) / (1024 ** 3)
        manifest["levels"][str(c)] = {
            "file": out_path.name,
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "total_requests": n_reqs,
            "unique_prefixes": n_reqs,
            "input_mean_tokens": round(sum(in_toks_list) / len(in_toks_list), 1),
            "input_p50_tokens": percentile(in_toks_list, 50),
            "input_p95_tokens": percentile(in_toks_list, 95),
            "max_tokens_out_mean": round(sum(out_caps) / len(out_caps), 1),
            "est_cumulative_kv_gib": round(total_kv_gib, 2),
            "bucket_counts": bucket_counts,
        }
        print(
            f"[e2e-80k-random] C{c}: reqs={n_reqs}, avg_in={sum(in_toks_list)/len(in_toks_list):.0f}, "
            f"est_kv={total_kv_gib:.1f} GiB -> {out_path.name}",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def build_master_blueprint(
    docs: list[dict[str, Any]],
    out_path: Path,
    model: str,
    seed: int,
) -> dict[str, Any]:
    """Generate the 240 master reusable sessions + one-shot cold pools needed by C8/C16/C32/C64.

    Each Agent/Multi-Turn master session defines Turn 0 user prompt + Turn 1..K user follow-ups.
    The `record` step queries the live model to fill genuine `assistant` replies for each turn.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 200)
    by_kind = partition_docs_by_kind(docs)

    n_master = 240
    buckets = make_stratified_bucket_sequence(n_master, rng)
    kinds = make_stratified_kind_sequence(n_master, rng)

    # Determine max turn depth required per session index:
    # - First 32 sessions (used in C8 with 182 reusable reqs => ~5.7 turns avg): need up to turn 6 (5 recorded replies: 0..4)
    # - Hot tier (indices 32..71, top 30% of 240): need up to turn 4 (4 recorded replies: 0..3)
    # - Warm long-tail (indices 72..239): need up to turn 2 (2 recorded replies: 0..1)
    master_sessions: list[dict[str, Any]] = []
    kind_cursors = {"agent": 0, "multiturn": 0, "rag": 0}
    total_record_calls = 0

    for s_idx in range(n_master):
        bname, lo, hi, out_max = buckets[s_idx]
        kind = kinds[s_idx]
        pool = by_kind[kind]
        doc = pool[(kind_cursors[kind] * 3 + s_idx) % len(pool)]
        kind_cursors[kind] += 1

        # Reserve ~2-4K headroom below hi for multi-turn incremental growth so mean stays ~80K
        target_base = rng.randint(lo, hi)
        if kind in ("agent", "multiturn"):
            target_base = max(lo, target_base - 2048)

        sid = f"e2e80k-s{s_idx:03d}-{kind[:2]}"
        prefix_text, prefix_toks = make_unique_prefix_accurate(doc, sid, target_base, rng)

        if s_idx < 10:
            max_visits = 7  # C8 hot tier (top ~30% of 32): up to 7 visits (6 recorded assistant turns)
        elif s_idx < 32:
            max_visits = 6  # C8 warm tier (remaining 22 of 32): up to 6 visits (5 recorded assistant turns)
        elif s_idx < 72:
            max_visits = 5  # C16/C32/C64 hot tier (top 30% of 240): up to 5 visits (4 recorded assistant turns)
        else:
            max_visits = 3  # C16/C32/C64 warm long-tail: up to 3 visits (2 recorded assistant turns)

        record_assistant_turns = (max_visits - 1) if kind in ("agent", "multiturn") else 0

        if kind == "agent":
            t0_q = AGENT_T0_PROMPTS[s_idx % len(AGENT_T0_PROMPTS)]
            t0_user = f"{prefix_text}\n\n[Engineering Investigation — Step 0]\n{t0_q}"
            followups = [
                make_followup_user_text(doc, "agent", t, rng.randint(1024, 1792), rng)
                for t in range(1, max_visits)
            ]
            total_record_calls += record_assistant_turns
        elif kind == "multiturn":
            t0_q = MULTITURN_T0_PROMPTS[s_idx % len(MULTITURN_T0_PROMPTS)]
            t0_user = f"{prefix_text}\n\n[Document Analysis — Turn 0]\n{t0_q}"
            followups = [
                make_followup_user_text(doc, "multiturn", t, rng.randint(1024, 1792), rng)
                for t in range(1, max_visits)
            ]
            total_record_calls += record_assistant_turns
        else:
            # RAG: shared byte-identical prefix + distinct real analytical questions (symmetric max_visits!)
            t0_user = f"{prefix_text}\n\n[Knowledge Base Query 0]\n{doc['question']}\nBe thorough and cite evidence."
            followups = [
                f"{prefix_text}\n\n[Knowledge Base Query {t}]\n{RAG_QUESTIONS[(s_idx + t) % len(RAG_QUESTIONS)]}"
                for t in range(1, max_visits)
            ]

        master_sessions.append(
            {
                "record_type": "master_session",
                "session_idx": s_idx,
                "session_id": sid,
                "kind": kind,
                "bucket": bname,
                "max_tokens": out_max,
                "domain": doc["domain"],
                "sub_domain": doc["sub_domain"],
                "doc_id": doc["id"],
                "base_est_tokens": est_tokens_accurate(t0_user),
                "max_visits": max_visits,
                "record_assistant_turns": record_assistant_turns,
                "t0_user": t0_user,
                "followups": followups,
            }
        )

    # Also pre-generate the 5% one-shot cold documents for each concurrency level
    cold_records: list[dict[str, Any]] = []
    for c, _, _, n_cold in REUSE_LEVELS:
        cbuckets = make_stratified_bucket_sequence(n_cold, rng)
        for j in range(n_cold):
            bname, lo, hi, out_max = cbuckets[j]
            doc = docs[(j * 17 + c * 11 + 5) % len(docs)]
            uid = f"e2e80k-reuse-c{c}-cold-{j:03d}"
            target_toks = rng.randint(lo, hi)
            prefix_text, _ = make_unique_prefix_accurate(doc, uid, target_toks, rng)
            user_text = (
                f"{prefix_text}\n\n[One-Shot Analysis]\n"
                f"{doc['question']}\nProvide a clear, evidence-backed response."
            )
            cold_records.append(
                {
                    "record_type": "oneshot_cold",
                    "level_c": c,
                    "cold_idx": j,
                    "request_id": uid,
                    "bucket": bname,
                    "max_tokens": out_max,
                    "domain": doc["domain"],
                    "est_tokens": est_tokens_accurate(user_text),
                    "user_text": user_text,
                }
            )

    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=3) as gz:
        gz.write(json.dumps({"record_type": "meta", "model": model, "seed": seed, "n_master": n_master}) + "\n")
        for s in master_sessions:
            gz.write(json.dumps(s, ensure_ascii=False) + "\n")
        for cr in cold_records:
            gz.write(json.dumps(cr, ensure_ascii=False) + "\n")

    n_agent = sum(1 for s in master_sessions if s["kind"] == "agent")
    n_mt = sum(1 for s in master_sessions if s["kind"] == "multiturn")
    n_rag = sum(1 for s in master_sessions if s["kind"] == "rag")
    avg_tok = sum(s["base_est_tokens"] for s in master_sessions) / len(master_sessions)
    print(
        f"[blueprint] 240 master sessions (agent={n_agent}, multiturn={n_mt}, rag={n_rag}), "
        f"avg_base={avg_tok:.0f} tok, total_record_calls={total_record_calls}, "
        f"oneshot_cold={len(cold_records)} -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return {
        "master_sessions": n_master,
        "agent": n_agent,
        "multiturn": n_mt,
        "rag": n_rag,
        "avg_base_tokens": round(avg_tok, 1),
        "total_record_calls": total_record_calls,
    }


def _call_record_completion(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: float = 600.0,
) -> tuple[str, str, int, int]:
    """Call live OpenAI endpoint (streaming) with transport retries. Returns (content, reasoning, prompt_tokens, completion_tokens)."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload = json.dumps(body).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{url.rstrip('/')}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            prompt_tokens = 0
            completion_tokens = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    usage = obj.get("usage")
                    if usage:
                        if usage.get("prompt_tokens"):
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            completion_tokens = int(usage["completion_tokens"])
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        if delta.get("reasoning_content"):
                            reasoning_parts.append(delta["reasoning_content"])
            return "".join(content_parts).strip(), "".join(reasoning_parts).strip(), prompt_tokens, completion_tokens
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(3.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def record_real_assistant_turns(
    blueprint_path: Path,
    out_recorded_path: Path,
    url: str,
    model: str,
    concurrency: int,
    record_max_tokens: int,
    retry_max_tokens: int,
) -> None:
    """Query live model wave-by-wave (Turn 0 -> Turn 1 -> ... -> Turn 4) so Turn 1+ hits KV cache!"""
    sessions: list[dict[str, Any]] = []
    with gzip.open(blueprint_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            row = json.loads(line)
            if row.get("record_type") == "master_session" and row.get("record_assistant_turns", 0) > 0:
                sessions.append(row)

    # Support resumable recording if partial file already exists
    recorded: dict[tuple[str, int], dict[str, Any]] = {}
    if out_recorded_path.exists():
        with gzip.open(out_recorded_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                row = json.loads(line)
                recorded[(row["session_id"], int(row["turn"]))] = row
        print(f"[record] Resumed {len(recorded)} already-recorded turns from {out_recorded_path}", flush=True)

    max_turn_depth = max(s["record_assistant_turns"] for s in sessions)
    t_all = time.perf_counter()

    for turn in range(max_turn_depth):
        todo = [
            s for s in sessions
            if s["record_assistant_turns"] > turn and (s["session_id"], turn) not in recorded
        ]
        if not todo:
            print(f"[record] Wave turn={turn}: 0 remaining (already recorded)", flush=True)
            continue

        print(f"[record] === Wave turn={turn}: recording {len(todo)} real model answers @ C={concurrency} ===", flush=True)
        t_wave = time.perf_counter()
        lock = threading.Lock()
        done_cnt = 0
        clean_content_cnt = 0
        retry_cnt = 0
        fallback_reasoning_cnt = 0

        def record_one(s: dict[str, Any]) -> dict[str, Any]:
            nonlocal done_cnt, clean_content_cnt, retry_cnt, fallback_reasoning_cnt
            sid = s["session_id"]
            # Build messages up to `turn` using previously recorded genuine assistant replies
            msgs: list[dict[str, str]] = [{"role": "user", "content": s["t0_user"]}]
            for prev_t in range(turn):
                prev_ans = recorded[(sid, prev_t)]["assistant_text"]
                msgs.append({"role": "assistant", "content": prev_ans})
                msgs.append({"role": "user", "content": s["followups"][prev_t]})

            # For turn 0, keep assistant answer concise so multi-turn context stays cleanly near ~80K
            t0 = time.perf_counter()
            content, reasoning, prompt_toks, comp_toks = _call_record_completion(url, model, msgs, record_max_tokens)
            used_retry = False
            source = "content"
            if len(content) < 40:
                # Model spent budget in <think> reasoning; retry with larger budget to get complete final content
                used_retry = True
                content2, reasoning2, prompt_toks2, comp_toks2 = _call_record_completion(url, model, msgs, retry_max_tokens)
                if len(content2) >= 40:
                    content, reasoning, prompt_toks, comp_toks = content2, reasoning2, prompt_toks2, comp_toks2
                else:
                    if len(content2) > len(content):
                        content, reasoning, prompt_toks, comp_toks = content2, reasoning2, prompt_toks2, comp_toks2
                    if len(content) < 40 and reasoning:
                        content = reasoning
                        source = "reasoning_fallback"
            elapsed = time.perf_counter() - t0
            if not content:
                raise RuntimeError(f"Empty model response for {sid} turn={turn}")

            rec = {
                "session_id": sid,
                "session_idx": s["session_idx"],
                "kind": s["kind"],
                "turn": turn,
                "source": source,
                "retried": used_retry,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "assistant_est_tokens": est_tokens_accurate(content),
                "elapsed_s": round(elapsed, 3),
                "assistant_text": content,
            }
            with lock:
                recorded[(sid, turn)] = rec
                done_cnt += 1
                if source == "content":
                    clean_content_cnt += 1
                else:
                    fallback_reasoning_cnt += 1
                if used_retry:
                    retry_cnt += 1
                if done_cnt % max(1, len(todo) // 6) == 0 or done_cnt == len(todo):
                    print(
                        f"  [turn={turn}] {done_cnt}/{len(todo)} done "
                        f"(clean_content={clean_content_cnt}, retried={retry_cnt}, "
                        f"reasoning_fb={fallback_reasoning_cnt}, wall={time.perf_counter()-t_wave:.1f}s)",
                        flush=True,
                    )
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(record_one, s) for s in todo]
            for f in futs:
                f.result()

        # Persist checkpoint after every wave so progress is never lost
        out_recorded_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_recorded_path.with_suffix(".tmp.gz")
        with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=3) as gz:
            for key in sorted(recorded.keys(), key=lambda x: (recorded[x]["session_idx"], x[1])):
                gz.write(json.dumps(recorded[key], ensure_ascii=False) + "\n")
        tmp_path.replace(out_recorded_path)
        print(
            f"[record] Wave turn={turn} saved ({len(recorded)} total turns) in {time.perf_counter()-t_wave:.1f}s",
            flush=True,
        )

    print(
        f"[record] ALL {len(recorded)} real model turns recorded in {time.perf_counter()-t_all:.1f}s -> {out_recorded_path}",
        flush=True,
    )


def finalize_reuse_suite(
    blueprint_path: Path,
    recorded_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Assemble final frozen C8 / C16 / C32 / C64 `e2e-80k-reuse` datasets using real recorded answers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    master_sessions: list[dict[str, Any]] = []
    cold_by_level: dict[int, list[dict[str, Any]]] = {}

    with gzip.open(blueprint_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            row = json.loads(line)
            rt = row.get("record_type")
            if rt == "meta":
                meta = row
            elif rt == "master_session":
                master_sessions.append(row)
            elif rt == "oneshot_cold":
                cold_by_level.setdefault(int(row["level_c"]), []).append(row)

    master_sessions.sort(key=lambda x: x["session_idx"])
    recorded: dict[tuple[str, int], dict[str, Any]] = {}
    clean_cnt = 0
    total_rec = 0
    with gzip.open(recorded_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            row = json.loads(line)
            recorded[(row["session_id"], int(row["turn"]))] = row
            total_rec += 1
            if row.get("source") == "content":
                clean_cnt += 1

    model = meta.get("model", "ds-v41")
    seed = int(meta.get("seed", 20261203))
    rng = random.Random(seed + 300)

    manifest: dict[str, Any] = {
        "name": "v41-e2e-80k-reuse",
        "model": model,
        "seed": seed,
        "mode": "end_to_end_no_prewarm_causal",
        "corpus": "LongBench-v2 (503 real docs) + live DeepSeek-V4.1-Flash recorded assistant turns",
        "recorded_turns_file": recorded_path.name,
        "recorded_turns_sha256": sha256_file(recorded_path),
        "recorded_turns_total": total_rec,
        "recorded_clean_content_pct": round(100.0 * clean_cnt / max(1, total_rec), 2),
        "levels": {},
    }

    for c, n_prefixes, total_reqs, n_cold in REUSE_LEVELS:
        active = master_sessions[:n_prefixes]
        cold_list = cold_by_level.get(c, [])[:n_cold]
        n_reusable_reqs = total_reqs - len(cold_list)

        # Allocate per-session visit counts:
        # Every session gets at least 2 visits (Turn 0 + Turn 1) so every prefix is genuinely reused,
        # and top 30% hot sessions get extra visits (Zipfian hot/warm long-tail distribution).
        visits = [2] * n_prefixes
        extra = n_reusable_reqs - sum(visits)
        hot_cut = max(1, int(round(n_prefixes * 0.30)))
        # Compute max allowed visits per session based on recorded turns available
        max_visits = []
        for s in active:
            if s["kind"] in ("agent", "multiturn"):
                # Turn 0 + up to record_assistant_turns followups
                max_visits.append(1 + s["record_assistant_turns"])
            else:
                max_visits.append(1 + len(s["followups"]))

        # First give 70% of extra visits to hot tier, 30% to warm long-tail tier (so warm tail ALSO gets 3rd revisit after eviction!)
        cursor_hot = 0
        cursor_warm = hot_cut
        while extra > 0:
            progressed = False
            # Try 2 hot then 1 warm
            for _ in range(2):
                if extra <= 0:
                    break
                for _step in range(hot_cut):
                    idx = cursor_hot % hot_cut
                    cursor_hot += 1
                    if visits[idx] < max_visits[idx]:
                        visits[idx] += 1
                        extra -= 1
                        progressed = True
                        break
            if extra > 0 and n_prefixes > hot_cut:
                span = n_prefixes - hot_cut
                for _step in range(span):
                    idx = hot_cut + (cursor_warm % span)
                    cursor_warm += 1
                    if visits[idx] < max_visits[idx]:
                        visits[idx] += 1
                        extra -= 1
                        progressed = True
                        break
            if not progressed:
                # Fallback: fill any session with headroom
                for idx in range(n_prefixes):
                    if extra <= 0:
                        break
                    if visits[idx] < max_visits[idx]:
                        visits[idx] += 1
                        extra -= 1
                        progressed = True
                if not progressed:
                    break

        # Build per-session turn sequences with real recorded assistant replies
        per_session_reqs: list[list[dict[str, Any]]] = []
        for s_idx, s in enumerate(active):
            sid = s["session_id"]
            kind = s["kind"]
            tier = "hot" if s_idx < hot_cut else "warm_tail"
            seq: list[dict[str, Any]] = []
            prev_rid: str | None = None
            base_tokens = s["base_est_tokens"]

            # Build cumulative messages for agent / multiturn
            cum_msgs: list[dict[str, str]] = [{"role": "user", "content": s["t0_user"]}]
            for t in range(visits[s_idx]):
                rid = f"e2e80k-c{c}-{sid}-t{t}"
                if t == 0:
                    msgs = list(cum_msgs)
                    in_toks = est_tokens_accurate(s["t0_user"])
                    cached_toks = 0
                    t_kind = f"{kind}_cold_t0"
                elif kind in ("agent", "multiturn"):
                    ans_text = recorded[(sid, t - 1)]["assistant_text"]
                    follow_text = s["followups"][t - 1]
                    prev_total = sum(est_tokens_accurate(m["content"]) for m in cum_msgs)
                    cum_msgs = cum_msgs + [
                        {"role": "assistant", "content": ans_text},
                        {"role": "user", "content": follow_text},
                    ]
                    msgs = list(cum_msgs)
                    in_toks = sum(est_tokens_accurate(m["content"]) for m in msgs)
                    # Conservative prefix hit estimate: at minimum previous user+assistant prefix up to last user
                    cached_toks = prev_total
                    t_kind = f"{kind}_reuse"
                else:
                    # RAG: shared byte-identical document prefix + distinct question
                    q_text = s["followups"][t - 1]
                    msgs = [{"role": "user", "content": q_text}]
                    in_toks = est_tokens_accurate(q_text)
                    cached_toks = max(0, base_tokens - 128)
                    t_kind = "rag_reuse"

                seq.append(
                    {
                        "request_id": rid,
                        "session_id": sid,
                        "session_idx": s_idx,
                        "tier": tier,
                        "turn": t,
                        "depends_on": prev_rid if kind in ("agent", "multiturn") else (seq[0]["request_id"] if t > 0 else None),
                        "traffic_kind": t_kind,
                        "business_type": kind,
                        "bucket": s["bucket"],
                        "domain": s["domain"],
                        "est_total_input_tokens": in_toks,
                        "est_cached_tokens": min(in_toks, cached_toks),
                        "est_non_cached_tokens": max(0, in_toks - min(in_toks, cached_toks)),
                        "body": {
                            "model": model,
                            "messages": msgs,
                            "max_tokens": s["max_tokens"],
                            "temperature": 0,
                            "stream": True,
                        },
                    }
                )
                prev_rid = rid
            per_session_reqs.append(seq)

        # Interleave requests smoothly (no t=0 all-cold spike!) while guaranteeing
        # topological order (Turn k always appears before Turn k+1) AND revisiting warm_tail
        # after other sessions have filled HBM + 32G RAM!
        # Strategy:
        #   - Wave 0 introduces sessions in chunks interleaved with Turn 1 of earlier sessions
        #     so warm sessions are actively reusing while new prefixes ramp up smoothly.
        # Interleave warm_tail + hot naturally (2 warm_tail : 1 hot) during ramp-up so:
        #   - hot sessions begin reusing early (smooth ramp, no giant cold-only burst)
        #   - warm_tail sessions sit untouched while remaining prefixes fill HBM + 32G RAM
        #   - then warm_tail sessions return in Wave 1/2 to genuinely exercise 32G RAM & 3FS read-back!
        ordered: list[dict[str, Any]] = []
        session_cursors = [0] * n_prefixes
        intro_order: list[int] = []
        h_i, w_i = 0, hot_cut
        while h_i < hot_cut or w_i < n_prefixes:
            if w_i < n_prefixes:
                intro_order.append(w_i); w_i += 1
            if w_i < n_prefixes:
                intro_order.append(w_i); w_i += 1
            if h_i < hot_cut:
                intro_order.append(h_i); h_i += 1
        intro_pos = 0
        introduced: list[int] = []

        # Ramp-up: introduce batches of ~max(8, c) new sessions alternating with hot follow-ups
        batch_sz = max(8, min(24, c))
        while intro_pos < len(intro_order):
            chunk = intro_order[intro_pos : intro_pos + batch_sz]
            intro_pos += batch_sz
            for idx in chunk:
                ordered.append(per_session_reqs[idx][0])
                session_cursors[idx] = 1
                introduced.append(idx)
            # Emit Turn 1+ follow-ups from already-introduced HOT sessions (keep warm_tail untouched to spill!)
            eligible_hot = [
                idx for idx in introduced[:-len(chunk)]
                if idx < hot_cut and session_cursors[idx] < len(per_session_reqs[idx])
            ]
            for idx in eligible_hot[: max(4, batch_sz // 2)]:
                t = session_cursors[idx]
                ordered.append(per_session_reqs[idx][t])
                session_cursors[idx] += 1

        # Remaining follow-up rounds: cycle across all sessions (hot + warm_tail interleaved)
        # so warm_tail sessions evicted to 32G RAM / 3FS are genuinely revisited!
        while True:
            rem = [idx for idx in range(n_prefixes) if session_cursors[idx] < len(per_session_reqs[idx])]
            if not rem:
                break
            # Order each wave: warm_tail oldest-first interleaved with hot
            rem_hot = [idx for idx in rem if idx < hot_cut]
            rem_warm = [idx for idx in rem if idx >= hot_cut]
            wave: list[int] = []
            hi_i, wi_i = 0, 0
            while hi_i < len(rem_hot) or wi_i < len(rem_warm):
                if wi_i < len(rem_warm):
                    wave.append(rem_warm[wi_i]); wi_i += 1
                if wi_i < len(rem_warm):
                    wave.append(rem_warm[wi_i]); wi_i += 1
                if hi_i < len(rem_hot):
                    wave.append(rem_hot[hi_i]); hi_i += 1
            for idx in wave:
                t = session_cursors[idx]
                ordered.append(per_session_reqs[idx][t])
                session_cursors[idx] += 1

        # Uniformly interleave the 5% one-shot cold requests across the stream
        final_records: list[dict[str, Any]] = []
        total_out_n = len(ordered) + len(cold_list)
        cold_positions = {
            int(round((i + 0.5) * total_out_n / max(1, len(cold_list))))
            for i in range(len(cold_list))
        }
        cur_p = 0
        while len(cold_positions) < len(cold_list):
            if cur_p not in cold_positions:
                cold_positions.add(cur_p)
            cur_p += 1

        ord_i = 0
        cold_i = 0
        for pos in range(total_out_n):
            if pos in cold_positions and cold_i < len(cold_list):
                cr = cold_list[cold_i]
                cold_i += 1
                final_records.append(
                    {
                        "request_id": cr["request_id"],
                        "session_id": cr["request_id"],
                        "session_idx": -1,
                        "tier": "cold_oneshot",
                        "turn": 0,
                        "depends_on": None,
                        "traffic_kind": "cold_oneshot",
                        "business_type": "cold",
                        "bucket": cr["bucket"],
                        "domain": cr["domain"],
                        "est_total_input_tokens": cr["est_tokens"],
                        "est_cached_tokens": 0,
                        "est_non_cached_tokens": cr["est_tokens"],
                        "body": {
                            "model": model,
                            "messages": [{"role": "user", "content": cr["user_text"]}],
                            "max_tokens": cr["max_tokens"],
                            "temperature": 0,
                            "stream": True,
                        },
                    }
                )
            else:
                final_records.append(ordered[ord_i])
                ord_i += 1

        # Sanity check topological causal order
        seen_rids: set[str] = set()
        for rec in final_records:
            dep = rec.get("depends_on")
            if dep is not None and dep not in seen_rids:
                raise RuntimeError(f"Causal order violation in C{c}: {rec['request_id']} depends on unseen {dep}")
            seen_rids.add(rec["request_id"])

        out_path = out_dir / f"c{c}.requests.jsonl.gz"
        with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=3) as gz:
            for rec in final_records:
                gz.write(json.dumps(rec, ensure_ascii=False) + "\n")

        in_list = [r["est_total_input_tokens"] for r in final_records]
        cached_list = [r["est_cached_tokens"] for r in final_records]
        unique_kv_toks = sum(s["base_est_tokens"] for s in active) + sum(cr["est_tokens"] for cr in cold_list)
        unique_kv_gib = (unique_kv_toks * V41_KV_BYTES_PER_TOKEN) / (1024 ** 3)
        overall_hit_pct = 100.0 * sum(cached_list) / max(1, sum(in_list))
        half_idx = len(final_records) // 2
        second_half_hit_pct = 100.0 * sum(cached_list[half_idx:]) / max(1, sum(in_list[half_idx:]))
        biz_counts: dict[str, int] = {}
        bucket_counts: dict[str, int] = {}
        for r in final_records:
            biz_counts[r["business_type"]] = biz_counts.get(r["business_type"], 0) + 1
            bucket_counts[r["bucket"]] = bucket_counts.get(r["bucket"], 0) + 1

        manifest["levels"][str(c)] = {
            "file": out_path.name,
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
            "total_requests": len(final_records),
            "reusable_prefixes": n_prefixes,
            "oneshot_cold_requests": len(cold_list),
            "input_mean_tokens": round(sum(in_list) / len(in_list), 1),
            "input_p50_tokens": percentile(in_list, 50),
            "input_p95_tokens": percentile(in_list, 95),
            "est_unique_kv_gib": round(unique_kv_gib, 2),
            "est_e2e_token_hit_pct": round(overall_hit_pct, 2),
            "est_second_half_token_hit_pct": round(second_half_hit_pct, 2),
            "business_counts": biz_counts,
            "bucket_counts": bucket_counts,
        }
        print(
            f"[e2e-80k-reuse] C{c}: reqs={len(final_records)}, prefixes={n_prefixes}+cold={len(cold_list)}, "
            f"avg_in={sum(in_list)/len(in_list):.0f}, unique_kv={unique_kv_gib:.1f} GiB, "
            f"e2e_hit={overall_hit_pct:.1f}% (2nd_half={second_half_hit_pct:.1f}%), biz={biz_counts}",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build & record standardized E2E 80K datasets")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Build e2e-80k-random + master 240-session blueprint from LongBench v2")
    p_prep.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--model", default="ds-v41")
    p_prep.add_argument("--seed", type=int, default=20261203)

    p_rec = sub.add_parser("record", help="Record genuine assistant responses against live OpenAI endpoint")
    p_rec.add_argument("--blueprint", type=Path, required=True)
    p_rec.add_argument("--out-recorded", type=Path, required=True)
    p_rec.add_argument("--url", required=True)
    p_rec.add_argument("--model", default="ds-v41")
    p_rec.add_argument("--concurrency", type=int, default=24)
    p_rec.add_argument("--record-max-tokens", type=int, default=1024)
    p_rec.add_argument("--retry-max-tokens", type=int, default=2048)

    p_fin = sub.add_parser("finalize", help="Assemble frozen e2e-80k-reuse C8..C64 from blueprint + recorded turns")
    p_fin.add_argument("--blueprint", type=Path, required=True)
    p_fin.add_argument("--recorded", type=Path, required=True)
    p_fin.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "prepare":
        docs = load_rich_corpus(args.corpus)
        print(f"[prepare] Loaded {len(docs)} usable documents from {args.corpus}", flush=True)
        build_random_suite(docs, args.out_dir / "e2e-80k-random", args.model, args.seed)
        build_master_blueprint(
            docs, args.out_dir / "e2e-80k-reuse" / "master_blueprint.jsonl.gz", args.model, args.seed
        )
    elif args.cmd == "record":
        record_real_assistant_turns(
            args.blueprint,
            args.out_recorded,
            args.url,
            args.model,
            args.concurrency,
            args.record_max_tokens,
            args.retry_max_tokens,
        )
    elif args.cmd == "finalize":
        finalize_reuse_suite(args.blueprint, args.recorded, args.out_dir)


if __name__ == "__main__":
    main()
