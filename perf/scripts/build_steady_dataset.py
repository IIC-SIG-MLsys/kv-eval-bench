#!/usr/bin/env python3
"""Build DeepSeek-V4.1-Flash steady-state online & 3FS-tiering benchmark datasets.

Uses real natural-language & code corpora (LongBench v2) so that:
  1. MTP / NextN speculative decoding keeps realistic draft acceptance rates.
  2. Natural EOS output lengths are preserved (no gibberish degenerate loops).
  3. L2 (`l2-steady-mix`) separates `prewarm` (not measured) from `steady` (measured),
     mixing 4 DeepSeek-style length buckets (<16K / 16-64K / 64-128K / 128-156K)
     with ~80% warm incremental suffix hits + ~20% brand-new cold arrivals.
  4. L3 (`l3-3fs-tiering`) sizes unique KV working set to ~1.8x local RAM capacity
     (DeepSeek-V4.1 MLA KV ~= 7.9 KiB/token) with Zipfian hot/warm/cold reuse
     so 3FS Spill & Read-back are genuinely exercised against pure-RAM baselines.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

DEFAULT_CORPUS = Path(__file__).resolve().parent / "longbench_v2.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "datasets"

# Empirical MLA KV reference footprint (~340 MiB per 44k tokens -> ~7.91 KiB/token)
V41_KV_BYTES_PER_TOKEN = 8100
CHARS_PER_TOKEN = 3.8  # Conservative EN/code/ZH blend for LongBench v2

# DeepSeek 4-tier length buckets calibrated to ~98K mean input tokens
# (0.10*12K + 0.20*42K + 0.40*98K + 0.30*162K ~= 97.4K base + ~3.5K warm suffix ~= 98-100K mean)
L2_BUCKETS = [
    ("lt16k", 0.10, 8192, 15360),
    ("16k_64k", 0.20, 24576, 59392),
    ("64k_128k", 0.40, 73728, 122880),
    ("128k_200k", 0.30, 131072, 192512),
]

FOLLOWUP_PROMPTS = [
    "Based on the document and the new excerpt above, summarize the three most critical technical constraints and cite exact evidence.",
    "Compare the newly appended section against the earlier context: list any contradictions, updated figures, or newly introduced requirements.",
    "Extract a structured JSON-like breakdown of key entities, milestones, and failure modes mentioned across the full context so far.",
    "Given the additional passage above, explain the root cause of the main issue and propose a concrete step-by-step verification checklist.",
    "Synthesize the earlier background with the latest update above into a concise executive brief with clear bullet points.",
]


def est_tokens(text: str) -> int:
    return max(1, int(round(len(text) / CHARS_PER_TOKEN)))


def slice_text_tokens(text: str, start_tok: int, num_toks: int) -> str:
    start_c = int(start_tok * CHARS_PER_TOKEN)
    end_c = int((start_tok + num_toks) * CHARS_PER_TOKEN)
    if start_c >= len(text):
        start_c = start_c % max(1, len(text) // 2)
        end_c = start_c + int(num_toks * CHARS_PER_TOKEN)
    chunk = text[start_c:end_c]
    # Trim to clean whitespace boundary when possible
    if end_c < len(text):
        last_nl = chunk.rfind("\n")
        if last_nl > len(chunk) * 0.85:
            chunk = chunk[:last_nl]
    return chunk


def load_corpus(corpus_path: Path) -> list[dict[str, Any]]:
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
                "question": item.get("question", "Summarize the key points of this document."),
                "context": ctx,
                "est_tokens": est_tokens(ctx),
            }
        )
    if not docs:
        raise RuntimeError(f"No usable documents loaded from {corpus_path}")
    return docs


def make_unique_prefix(
    doc: dict[str, Any],
    doc_uid: str,
    target_tokens: int,
    rng: random.Random,
) -> tuple[str, int]:
    """Build a unique real-text prefix of ~target_tokens with a unique session header
    so distinct documents never accidentally collide in prefix cache."""
    ctx = doc["context"]
    header = (
        f"[Document-Session: {doc_uid} | Domain: {doc['domain']}]\n"
        "You are an expert technical analyst. Read the reference document carefully.\n\n"
    )
    need_toks = max(512, target_tokens - est_tokens(header))
    pieces = [header]
    remaining = need_toks
    offset = rng.randint(0, max(0, doc["est_tokens"] - min(doc["est_tokens"], remaining) - 1))
    seg = 0
    while remaining > 0:
        avail = max(1, doc["est_tokens"] - offset)
        take = min(remaining, avail)
        part = slice_text_tokens(ctx, offset, take)
        if seg > 0:
            pieces.append(f"\n\n--- [Continued Reference Excerpt {seg} | {doc_uid}] ---\n")
        pieces.append(part)
        remaining -= max(1, est_tokens(part))
        offset = (offset + take + 1024) % max(1, doc["est_tokens"])
        seg += 1
        if seg > 12:
            break
    full = "".join(pieces)
    return full, est_tokens(full)


def make_incremental_suffix(
    doc: dict[str, Any],
    turn_idx: int,
    suffix_tokens: int,
    rng: random.Random,
) -> str:
    """Create a real natural-language incremental suffix (~1K-6K tokens) + analytical question."""
    offset = rng.randint(0, max(0, doc["est_tokens"] - suffix_tokens - 1))
    excerpt = slice_text_tokens(doc["context"], offset, max(256, suffix_tokens - 80))
    q = FOLLOWUP_PROMPTS[turn_idx % len(FOLLOWUP_PROMPTS)]
    return (
        f"\n\n[Turn {turn_idx} Incremental Update]\n"
        f"{excerpt}\n\n"
        f"[Turn {turn_idx} Question]\n{q}"
    )


def make_openai_body(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_l2_steady_mix(
    docs: list[dict[str, Any]],
    out_dir: Path,
    model: str,
    levels: list[int],
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Build L2 Online Steady-State Mix:
    - Phase `prewarm`: warm base sessions (excluded from steady metrics).
    - Phase `steady`: 80% warm incremental turns (cached prefix + 1K-6K new suffix)
      + 20% brand-new cold documents uniformly interleaved across 4 length buckets.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest: dict[str, Any] = {
        "name": "v41-l2-steady-mix",
        "model": model,
        "description": (
            "DeepSeek-aligned online steady-state benchmark: explicit prewarm phase (unmeasured) "
            "+ steady measurement phase with 80% warm multi-turn incremental (1K-6K new suffix) "
            "+ 20% brand-new cold arrivals across 4 length buckets (<16K/16-64K/64-128K/128-156K), "
            "built from real LongBench v2 natural-language/code documents for realistic MTP & EOS."
        ),
        "max_tokens": max_tokens,
        "allow_eos": True,
        "buckets": {name: {"weight": w, "min_tok": lo, "max_tok": hi} for name, w, lo, hi in L2_BUCKETS},
        "levels": {},
    }

    bucket_names = [b[0] for b in L2_BUCKETS]
    bucket_weights = [b[1] for b in L2_BUCKETS]
    bucket_ranges = {b[0]: (b[2], b[3]) for b in L2_BUCKETS}

    for c in levels:
        # Full uncapped sessions & strict 80% warm / 20% cold across all concurrency levels.
        # Against a 256 GiB Host RAM pool (80% spill watermark = 204.8 GiB), even C128 (~170-180 GiB)
        # stays 100% in-RAM with zero artificial session capping.
        n_warm_sessions = max(16, c)
        n_steady_total = max(64, c * 4)
        n_steady_cold = max(8, int(round(n_steady_total * 0.20)))
        n_steady_warm = n_steady_total - n_steady_cold

        records: list[dict[str, Any]] = []
        warm_pool: list[dict[str, Any]] = []
        bucket_counts = {name: 0 for name in bucket_names}
        unique_kv_tokens = 0

        # 1. Prewarm phase: seed warm sessions into KV cache (not counted in steady metrics)
        for s_idx in range(n_warm_sessions):
            bname = rng.choices(bucket_names, weights=bucket_weights, k=1)[0]
            lo, hi = bucket_ranges[bname]
            target_toks = rng.randint(lo, hi)
            doc = docs[(s_idx * 7 + c) % len(docs)]
            doc_uid = f"l2-c{c}-warm-{s_idx:04d}"
            prefix_text, prefix_toks = make_unique_prefix(doc, doc_uid, target_toks, rng)
            unique_kv_tokens += prefix_toks

            t0_user = (
                f"{prefix_text}\n\n[Initial Question]\n"
                f"{doc['question']}\nProvide a concise initial overview."
            )
            rid = f"c{c}-prewarm-{s_idx:04d}"
            records.append(
                {
                    "request_id": rid,
                    "phase": "prewarm",
                    "kind": "prewarm_seed",
                    "session_id": doc_uid,
                    "doc_group": doc_uid,
                    "bucket": bname,
                    "turn": 0,
                    "est_total_input_tokens": est_tokens(t0_user),
                    "est_cached_tokens": 0,
                    "est_non_cached_tokens": est_tokens(t0_user),
                    "body": make_openai_body(
                        model,
                        [{"role": "user", "content": t0_user}],
                        max_tokens=64,  # Fast prewarm: populate prefix KV without wasting decode time
                    ),
                }
            )
            warm_pool.append(
                {
                    "doc": doc,
                    "doc_uid": doc_uid,
                    "bucket": bname,
                    "base_user": t0_user,
                    "base_tokens": est_tokens(t0_user),
                    "turn_counter": 0,
                }
            )

        # 2. Steady phase: uniformly interleave 20% brand-new cold + 80% warm incremental requests
        # Place cold slots evenly across [0 .. n_steady_total - 1] so cold load is stationary
        cold_positions = {
            int(round((i + 0.5) * n_steady_total / n_steady_cold))
            for i in range(n_steady_cold)
        }
        # Adjust in case rounding collapsed any index
        pos_cursor = 0
        while len(cold_positions) < n_steady_cold:
            if pos_cursor not in cold_positions:
                cold_positions.add(pos_cursor)
            pos_cursor += 1

        cold_idx = 0
        warm_idx = 0
        steady_input_tokens = []
        steady_non_cached_tokens = []

        for step in range(n_steady_total):
            if step in cold_positions:
                bname = rng.choices(bucket_names, weights=bucket_weights, k=1)[0]
                lo, hi = bucket_ranges[bname]
                target_toks = rng.randint(lo, hi)
                doc = docs[(n_warm_sessions + cold_idx * 11 + c) % len(docs)]
                doc_uid = f"l2-c{c}-cold-{cold_idx:04d}"
                prefix_text, prefix_toks = make_unique_prefix(doc, doc_uid, target_toks, rng)
                unique_kv_tokens += prefix_toks
                user_text = (
                    f"{prefix_text}\n\n[Analysis Request]\n"
                    f"{doc['question']}\nExplain your reasoning clearly and thoroughly."
                )
                in_toks = est_tokens(user_text)
                bucket_counts[bname] += 1
                steady_input_tokens.append(in_toks)
                steady_non_cached_tokens.append(in_toks)
                records.append(
                    {
                        "request_id": f"c{c}-steady-{step:04d}-cold",
                        "phase": "steady",
                        "kind": "cold_new",
                        "session_id": doc_uid,
                        "doc_group": doc_uid,
                        "bucket": bname,
                        "turn": 0,
                        "est_total_input_tokens": in_toks,
                        "est_cached_tokens": 0,
                        "est_non_cached_tokens": in_toks,
                        "body": make_openai_body(
                            model,
                            [{"role": "user", "content": user_text}],
                            max_tokens=max_tokens,
                        ),
                    }
                )
                cold_idx += 1
            else:
                # Warm incremental hit: reuse a pre-warmed session's exact cached prefix + 1K-6K new suffix
                sess = warm_pool[warm_idx % len(warm_pool)]
                sess["turn_counter"] += 1
                turn_no = sess["turn_counter"]
                suffix_toks = rng.randint(1024, 6144)
                suffix = make_incremental_suffix(sess["doc"], turn_no, suffix_toks, rng)
                # Keep exact byte-for-byte prefix of t0_user so KV prefix cache hits 100% of base_user
                full_user = sess["base_user"] + suffix
                cached_toks = sess["base_tokens"]
                new_toks = est_tokens(suffix)
                total_toks = cached_toks + new_toks
                bucket_counts[sess["bucket"]] += 1
                steady_input_tokens.append(total_toks)
                steady_non_cached_tokens.append(new_toks)
                records.append(
                    {
                        "request_id": f"c{c}-steady-{step:04d}-warm",
                        "phase": "steady",
                        "kind": "warm_incremental",
                        "session_id": sess["doc_uid"],
                        "doc_group": sess["doc_uid"],
                        "bucket": sess["bucket"],
                        "turn": turn_no,
                        "est_total_input_tokens": total_toks,
                        "est_cached_tokens": cached_toks,
                        "est_non_cached_tokens": new_toks,
                        "body": make_openai_body(
                            model,
                            [{"role": "user", "content": full_user}],
                            max_tokens=max_tokens,
                        ),
                    }
                )
                warm_idx += 1

        gz_path = out_dir / f"c{c}.requests.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as gz:
            for row in records:
                gz.write(json.dumps(row, ensure_ascii=False) + "\n")

        steady_input_tokens.sort()
        steady_non_cached_tokens.sort()
        est_kv_gib = round(unique_kv_tokens * V41_KV_BYTES_PER_TOKEN / (1024**3), 2)
        mean_in = int(round(sum(steady_input_tokens) / max(1, len(steady_input_tokens))))
        manifest["levels"][str(c)] = {
            "file": gz_path.name,
            "sha256": sha256_file(gz_path),
            "bytes": gz_path.stat().st_size,
            "prewarm_requests": n_warm_sessions,
            "steady_requests": n_steady_total,
            "steady_warm_requests": warm_idx,
            "steady_cold_requests": cold_idx,
            "warm_ratio": round(warm_idx / n_steady_total, 3),
            "bucket_counts": bucket_counts,
            "est_unique_kv_gib": est_kv_gib,
            "steady_input_mean_tokens": mean_in,
            "steady_input_p50_tokens": steady_input_tokens[len(steady_input_tokens) // 2],
            "steady_input_p95_tokens": steady_input_tokens[int(len(steady_input_tokens) * 0.95)],
            "steady_non_cached_p50_tokens": steady_non_cached_tokens[len(steady_non_cached_tokens) // 2],
            "steady_non_cached_p95_tokens": steady_non_cached_tokens[int(len(steady_non_cached_tokens) * 0.95)],
        }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_l3_3fs_tiering(
    docs: list[dict[str, Any]],
    out_dir: Path,
    model: str,
    max_tokens: int,
    seed: int,
    profiles: list[tuple[str, int, int, int]],
) -> dict[str, Any]:
    """Build L3 Over-RAM Working-Set 3FS Tiering Benchmarks.

    Each profile: (profile_name, target_working_set_gib, doc_tokens, steady_requests)
    - Prewarm seeds enough unique real-text documents so total MLA KV ~= target_working_set_gib
      (~1.8x local RAM capacity, forcing older docs to spill to 3FS).
    - Steady phase replays 75% Zipfian warm/long-tail document hits (oldest docs must read back
      from 3FS, while pure-RAM HiCache evicts & recomputes) + 25% brand-new cold docs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 999)
    manifest: dict[str, Any] = {
        "name": "v41-l3-3fs-tiering",
        "model": model,
        "description": (
            "Over-RAM working-set benchmark for evaluating DistKV+3FS vs pure-RAM (HiCache): "
            "prewarms ~1.8x RAM unique KV footprint, then replays Zipfian hot/warm/long-tail "
            "prefix hits (forcing 3FS read-backs) mixed with incremental cold arrivals."
        ),
        "v41_kv_bytes_per_token_est": V41_KV_BYTES_PER_TOKEN,
        "profiles": {},
    }

    for name, target_ws_gib, doc_toks, n_steady in profiles:
        bytes_per_doc = doc_toks * V41_KV_BYTES_PER_TOKEN
        n_docs = max(12, int(math.ceil(target_ws_gib * (1024**3) / bytes_per_doc)))
        records: list[dict[str, Any]] = []
        pool: list[dict[str, Any]] = []

        # 1. Prewarm: seed n_docs unique documents in order (oldest will be evicted from RAM -> 3FS)
        for i in range(n_docs):
            doc = docs[(i * 5) % len(docs)]
            doc_uid = f"l3-{name}-doc-{i:04d}"
            prefix_text, prefix_toks = make_unique_prefix(doc, doc_uid, doc_toks, rng)
            base_user = f"{prefix_text}\n\n[Initial Summary]\n{doc['question']}"
            records.append(
                {
                    "request_id": f"{name}-prewarm-{i:04d}",
                    "phase": "prewarm",
                    "kind": "prewarm_seed",
                    "session_id": doc_uid,
                    "doc_group": doc_uid,
                    "doc_index": i,
                    "est_total_input_tokens": est_tokens(base_user),
                    "est_cached_tokens": 0,
                    "est_non_cached_tokens": est_tokens(base_user),
                    "body": make_openai_body(
                        model,
                        [{"role": "user", "content": base_user}],
                        max_tokens=32,
                    ),
                }
            )
            pool.append(
                {
                    "doc": doc,
                    "doc_uid": doc_uid,
                    "doc_index": i,
                    "base_user": base_user,
                    "base_tokens": est_tokens(base_user),
                    "turns": 0,
                }
            )

        # 2. Steady phase:
        #   - 35% Hot (newest 25% docs -> likely still in RAM)
        #   - 45% Warm/Long-tail (oldest 50% docs -> evicted from RAM, MUST hit 3FS!)
        #   - 20% Brand-new Cold docs (sustained write/spill pressure)
        hot_slice = pool[int(n_docs * 0.75) :]
        cold_tail_slice = pool[: max(1, int(n_docs * 0.50))]
        n_new_cold = max(4, int(round(n_steady * 0.20)))
        cold_slots = {int(round((i + 0.5) * n_steady / n_new_cold)) for i in range(n_new_cold)}
        new_cold_idx = 0
        counts = {"ram_hot_hit": 0, "threefs_tail_hit": 0, "cold_new": 0}

        for step in range(n_steady):
            if step in cold_slots:
                doc = docs[(n_docs + new_cold_idx * 7) % len(docs)]
                doc_uid = f"l3-{name}-newcold-{new_cold_idx:04d}"
                prefix_text, _ = make_unique_prefix(doc, doc_uid, doc_toks, rng)
                user_text = f"{prefix_text}\n\n[Analysis]\n{doc['question']}"
                in_toks = est_tokens(user_text)
                counts["cold_new"] += 1
                records.append(
                    {
                        "request_id": f"{name}-steady-{step:04d}-cold",
                        "phase": "steady",
                        "kind": "cold_new",
                        "session_id": doc_uid,
                        "doc_group": doc_uid,
                        "est_total_input_tokens": in_toks,
                        "est_cached_tokens": 0,
                        "est_non_cached_tokens": in_toks,
                        "body": make_openai_body(
                            model, [{"role": "user", "content": user_text}], max_tokens=max_tokens
                        ),
                    }
                )
                new_cold_idx += 1
            else:
                # 45/80 = 56.25% chance pick from oldest evicted half (3FS target), else hot RAM half
                if rng.random() < 0.5625:
                    sess = rng.choice(cold_tail_slice)
                    kind = "threefs_tail_hit"
                else:
                    sess = rng.choice(hot_slice)
                    kind = "ram_hot_hit"
                sess["turns"] += 1
                suffix = make_incremental_suffix(sess["doc"], sess["turns"], rng.randint(1024, 4096), rng)
                full_user = sess["base_user"] + suffix
                new_toks = est_tokens(suffix)
                counts[kind] += 1
                records.append(
                    {
                        "request_id": f"{name}-steady-{step:04d}-{kind}",
                        "phase": "steady",
                        "kind": kind,
                        "session_id": sess["doc_uid"],
                        "doc_group": sess["doc_uid"],
                        "doc_index": sess["doc_index"],
                        "est_total_input_tokens": sess["base_tokens"] + new_toks,
                        "est_cached_tokens": sess["base_tokens"],
                        "est_non_cached_tokens": new_toks,
                        "body": make_openai_body(
                            model, [{"role": "user", "content": full_user}], max_tokens=max_tokens
                        ),
                    }
                )

        gz_path = out_dir / f"{name}.requests.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as gz:
            for row in records:
                gz.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest["profiles"][name] = {
            "file": gz_path.name,
            "sha256": sha256_file(gz_path),
            "bytes": gz_path.stat().st_size,
            "target_working_set_gib": target_ws_gib,
            "doc_tokens": doc_toks,
            "prewarm_docs": n_docs,
            "est_prewarm_kv_gib": round(n_docs * bytes_per_doc / (1024**3), 2),
            "steady_requests": n_steady,
            "steady_mix_counts": counts,
        }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V4.1 L2 steady-mix & L3 3FS-tiering datasets")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default="ds-v41")
    parser.add_argument("--levels", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--skip-l3-full", action="store_true", help="Skip large 220 GiB L3 file generation")
    args = parser.parse_args()

    print(f"Loading real corpus from {args.corpus} ...")
    docs = load_corpus(args.corpus)
    print(f"Loaded {len(docs)} documents.")

    print("Building L2 steady-state mixed-length dataset ...")
    l2_manifest = build_l2_steady_mix(
        docs=docs,
        out_dir=args.out / "l2-steady-mix",
        model=args.model,
        levels=args.levels,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    for lvl, info in l2_manifest["levels"].items():
        print(
            f"  [L2 C{lvl}] prewarm={info['prewarm_requests']} steady={info['steady_requests']} "
            f"(warm={info['steady_warm_requests']}/cold={info['steady_cold_requests']}, "
            f"inMean={info['steady_input_mean_tokens']}, inP50={info['steady_input_p50_tokens']}, "
            f"newP50={info['steady_non_cached_p50_tokens']}, kv={info['est_unique_kv_gib']} GiB, "
            f"gz={info['bytes']/1e6:.1f} MB)"
        )

    l3_profiles = [
        # Single clean over-RAM profile for 256 GiB RAM pool (~380 GiB unique KV -> ~1.48x RAM)
        ("ram256g-ws380g", 380, 143360, 256),
    ]

    print("Building L3 over-RAM 3FS-tiering dataset ...")
    l3_manifest = build_l3_3fs_tiering(
        docs=docs,
        out_dir=args.out / "l3-3fs-tiering",
        model=args.model,
        max_tokens=args.max_tokens,
        seed=args.seed,
        profiles=l3_profiles,
    )
    for pname, info in l3_manifest["profiles"].items():
        print(
            f"  [L3 {pname}] prewarm_docs={info['prewarm_docs']} (~{info['est_prewarm_kv_gib']} GiB KV), "
            f"steady={info['steady_requests']} mix={info['steady_mix_counts']}, "
            f"gz={info['bytes']/1e6:.1f} MB"
        )


if __name__ == "__main__":
    main()
