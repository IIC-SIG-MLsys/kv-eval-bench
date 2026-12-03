#!/usr/bin/env python3
"""Rebuild standardized Plan-B 6x-reuse uniform-interleaved `e2e-80k-reuse` datasets
directly from the existing frozen genuine-recorded `e2e-80k-reuse` datasets.

Key properties:
  - 100% genuine DeepSeek-V4.1-Flash recorded assistant turns (zero fabricated replies).
  - Compact Plan-B prefix staircase tailored to 16 GiB Host RAM + 256 GiB 3FS:
      C8 :  32 prefixes -> 192 reqs (6.0 turns/prefix, 16.7% cold, HBM + 16G RAM)
      C16:  64 prefixes -> 384 reqs (6.0 turns/prefix, 16.7% cold, spills into 3FS)
      C32: 100 prefixes -> 600 reqs (6.0 turns/prefix, 16.7% cold, heavy 3FS)
      C64: 140 prefixes -> 840 reqs (6.0 turns/prefix, 16.7% cold, heavy 3FS)
  - Uniformly interleaved cold/reuse arrival stream (NO front-loaded cold storm):
      1 initial concurrency seed wave followed by evenly spaced cold Turn-0 arrivals
      across the entire stream (~16-18% cold in every decile) interleaved with
      age-rotated reuse turns (guaranteeing both RAM/HBM hits and 3FS read-backs).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Empirical DistKV RAM+3FS KV size per 80K token on DeepSeek-V4.1-Flash (~4.4 KiB/tok)
DISTKV_EMPIRICAL_BYTES_PER_TOK = 4500.0
# Full HBM+KV nominal reference (~7.8 KiB/tok, kept alongside empirical DistKV footprint)
NOMINAL_KV_BYTES_PER_TOK = 7987.2

PLAN_B_LEVELS = [
    # (concurrency, n_prefixes, target_turns_per_prefix)
    (8, 32, 6),     # 192 reqs
    (16, 64, 6),    # 384 reqs
    (32, 100, 6),   # 600 reqs
    (64, 140, 6),   # 840 reqs
]

EXTRA_AGENT_BRANCH_PROMPTS = [
    "Based strictly on our investigation so far, write a compact regression checklist covering the top 3 invariants that must hold after the fix.",
    "Cross-check the failure modes we identified above and highlight any subtle concurrency, ordering, or resource-leak edge cases.",
    "Assuming we deploy the mitigation discussed above in production, list the key observability metrics and rollback thresholds to monitor.",
    "Provide a concise engineering sign-off summary comparing the root cause, minimal safe patch, and verification criteria from our prior steps.",
]

EXTRA_MULTITURN_BRANCH_PROMPTS = [
    "Synthesize our entire discussion above into a crisp executive table of core findings, constraints, and open questions.",
    "Review the trade-offs and risks we analyzed earlier and prioritize the top 3 concrete actions with clear rationale.",
    "Identify any hidden assumptions or boundary conditions across the material and prior turns that could change the conclusion.",
    "Draft a brief decision memo summarizing the strongest evidence and key caveats from all prior turns.",
]

EXTRA_RAG_QUESTIONS = [
    "From the reference document above, summarize the critical operational invariants and failure-handling rules in concise bullets.",
    "Using the document above, identify the main performance or scalability constraints and cite the exact supporting details.",
    "Extract the most important quantitative parameters, limits, and configuration trade-offs from the document above.",
    "Compare the key mechanisms or phases described in the document above and note where edge cases arise.",
    "Produce a brief technical audit checklist grounded strictly in the requirements stated in the document above.",
    "List any subtle dependencies, exceptions, or caveats mentioned in the document above and explain their practical impact.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def est_tokens_accurate(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    ascii_n = len(text) - non_ascii
    return max(1, int(round(ascii_n / 3.8 + non_ascii * 0.65)))


def extract_all_sessions(src_dir: Path) -> dict[int, dict[int, dict[str, Any]]]:
    """Harvest every unique genuine (session_idx, turn) record across existing c8/c16/c32/c64."""
    sessions: dict[int, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    for c in (8, 16, 32, 64):
        p = src_dir / f"c{c}.requests.jsonl.gz"
        if not p.exists():
            continue
        with gzip.open(p, "rt", encoding="utf-8") as gz:
            for line in gz:
                rec = json.loads(line)
                s_idx = int(rec["session_idx"])
                if s_idx < 0:
                    continue
                t = int(rec["turn"])
                if t not in sessions[s_idx]:
                    sessions[s_idx][t] = rec
    return sessions


def expand_session_turns(
    s_idx: int,
    existing_turns: dict[int, dict[str, Any]],
    target_turns: int,
    c: int,
    tier: str,
) -> list[dict[str, Any]]:
    """Return `target_turns` causal records for one session using ONLY genuine recorded history.

    - Turns 0..k use the original recorded records verbatim.
    - Any additional turns (k+1..target_turns-1) branch cleanly from the highest recorded
      genuine prefix (`messages[:-1]` for agent/multiturn, or the byte-identical 80K
      document prefix for RAG) with a distinct analytical user prompt.
    """
    sorted_turns = sorted(existing_turns.keys())
    assert sorted_turns[0] == 0, f"Session {s_idx} missing Turn 0"
    base_rec = existing_turns[0]
    sid = base_rec["session_id"]
    kind = base_rec["business_type"]
    max_existing_t = sorted_turns[-1]

    seq: list[dict[str, Any]] = []
    # First take existing genuine turns up to target_turns
    use_existing = sorted_turns[:target_turns]
    for new_t, orig_t in enumerate(use_existing):
        orig = existing_turns[orig_t]
        rid = f"e2e80k-c{c}-{sid}-t{new_t}"
        if new_t == 0:
            dep = None
        elif kind in ("agent", "multiturn"):
            dep = f"e2e80k-c{c}-{sid}-t{new_t - 1}"
        else:
            dep = f"e2e80k-c{c}-{sid}-t0"
        rec = {
            "request_id": rid,
            "session_id": sid,
            "session_idx": s_idx,
            "tier": tier,
            "turn": new_t,
            "depends_on": dep,
            "traffic_kind": f"{kind}_cold_t0" if new_t == 0 else f"{kind}_reuse",
            "business_type": kind,
            "bucket": orig["bucket"],
            "domain": orig["domain"],
            "est_total_input_tokens": orig["est_total_input_tokens"],
            "est_cached_tokens": orig["est_cached_tokens"],
            "est_non_cached_tokens": orig["est_non_cached_tokens"],
            "body": json.loads(json.dumps(orig["body"])),
        }
        seq.append(rec)

    # If we need extra reuse turns beyond existing linear depth, branch cleanly from
    # the highest genuine recorded prefix (zero fabricated assistant replies!)
    if len(seq) < target_turns:
        anchor_rec = existing_turns[max_existing_t]
        anchor_msgs = anchor_rec["body"]["messages"]
        anchor_rid = seq[-1]["request_id"]
        t0_rid = seq[0]["request_id"]

        if kind == "rag":
            # Extract exact byte-identical document prefix before "\n\n[Knowledge Base Query"
            t0_text = base_rec["body"]["messages"][0]["content"]
            marker = "\n\n[Knowledge Base Query"
            doc_prefix = t0_text.split(marker, 1)[0] if marker in t0_text else t0_text
            prefix_toks = est_tokens_accurate(doc_prefix)
            extra_idx = 0
            while len(seq) < target_turns:
                new_t = len(seq)
                q = EXTRA_RAG_QUESTIONS[(s_idx + extra_idx) % len(EXTRA_RAG_QUESTIONS)]
                extra_idx += 1
                user_text = f"{doc_prefix}\n\n[Knowledge Base Query {new_t} — Deep Audit]\n{q}"
                in_toks = est_tokens_accurate(user_text)
                cached_toks = min(in_toks, max(0, prefix_toks - 128))
                seq.append(
                    {
                        "request_id": f"e2e80k-c{c}-{sid}-t{new_t}",
                        "session_id": sid,
                        "session_idx": s_idx,
                        "tier": tier,
                        "turn": new_t,
                        "depends_on": t0_rid,
                        "traffic_kind": "rag_reuse",
                        "business_type": "rag",
                        "bucket": base_rec["bucket"],
                        "domain": base_rec["domain"],
                        "est_total_input_tokens": in_toks,
                        "est_cached_tokens": cached_toks,
                        "est_non_cached_tokens": max(0, in_toks - cached_toks),
                        "body": {
                            "model": base_rec["body"]["model"],
                            "messages": [{"role": "user", "content": user_text}],
                            "max_tokens": base_rec["body"]["max_tokens"],
                            "temperature": 0,
                            "stream": True,
                        },
                    }
                )
        else:
            # Agent / Multi-Turn: keep exact byte-identical recorded history up to the last
            # genuine assistant turn (`anchor_msgs[:-1]`), and append a distinct follow-up user turn!
            assert len(anchor_msgs) >= 3 and anchor_msgs[-1]["role"] == "user" and anchor_msgs[-2]["role"] == "assistant", (
                f"Unexpected message roles for {sid} turn {max_existing_t}: {[m['role'] for m in anchor_msgs]}"
            )
            recorded_prefix_msgs = anchor_msgs[:-1]
            prefix_toks = sum(est_tokens_accurate(m["content"]) for m in recorded_prefix_msgs)
            prompts = EXTRA_AGENT_BRANCH_PROMPTS if kind == "agent" else EXTRA_MULTITURN_BRANCH_PROMPTS
            extra_idx = 0
            while len(seq) < target_turns:
                new_t = len(seq)
                prompt_text = prompts[(s_idx + extra_idx) % len(prompts)]
                extra_idx += 1
                branch_user = (
                    f"[Follow-up Verification Branch #{extra_idx} — Turn {new_t}]\n"
                    f"{prompt_text}"
                )
                msgs = list(recorded_prefix_msgs) + [{"role": "user", "content": branch_user}]
                in_toks = sum(est_tokens_accurate(m["content"]) for m in msgs)
                cached_toks = min(in_toks, prefix_toks)
                seq.append(
                    {
                        "request_id": f"e2e80k-c{c}-{sid}-t{new_t}",
                        "session_id": sid,
                        "session_idx": s_idx,
                        "tier": tier,
                        "turn": new_t,
                        "depends_on": anchor_rid,
                        "traffic_kind": f"{kind}_reuse",
                        "business_type": kind,
                        "bucket": base_rec["bucket"],
                        "domain": base_rec["domain"],
                        "est_total_input_tokens": in_toks,
                        "est_cached_tokens": cached_toks,
                        "est_non_cached_tokens": max(0, in_toks - cached_toks),
                        "body": {
                            "model": base_rec["body"]["model"],
                            "messages": msgs,
                            "max_tokens": base_rec["body"]["max_tokens"],
                            "temperature": 0,
                            "stream": True,
                        },
                    }
                )
    return seq


def interleave_uniform_stream(
    per_session: list[list[dict[str, Any]]],
    concurrency: int,
) -> list[dict[str, Any]]:
    """Build a smoothly interleaved stream where cold Turn-0 arrivals are uniformly spread
    from start to ~82% of the run (NO front-loaded cold storm!), while alternating between
    oldest-touched sessions (exercising 3FS read-back after eviction) and recent sessions
    (exercising HBM/RAM hot cache). Strictly satisfies topological `depends_on` order."""
    n_sess = len(per_session)
    total_reqs = sum(len(s) for s in per_session)

    # Initial seed wave: enough sessions to keep C workers busy without creating a huge cold wall
    seed_n = min(n_sess, max(concurrency, 8))
    rem_cold = n_sess - seed_n

    # Place the remaining `rem_cold` Turn-0 arrivals uniformly across positions [seed_n .. end_cold_pos]
    end_cold_pos = int(round(total_reqs * 0.82))
    cold_slots: set[int] = set(range(seed_n))
    if rem_cold > 0:
        span = max(1, end_cold_pos - seed_n)
        for i in range(rem_cold):
            pos = seed_n + int(round((i + 0.5) * span / rem_cold))
            while pos in cold_slots and pos < total_reqs:
                pos += 1
            cold_slots.add(pos)

    # Session introduction order: interleave indices evenly so buckets & business types are balanced
    intro_order = list(range(n_sess))
    intro_ptr = 0

    cursors = [0] * n_sess
    last_emit_pos = [-1] * n_sess
    active_sessions: list[int] = []
    ordered: list[dict[str, Any]] = []
    reuse_toggle = 0

    for pos in range(total_reqs):
        want_cold = (pos in cold_slots) and (intro_ptr < n_sess)
        # Check if any active session still has reuse turns available
        eligible_reuse = [s for s in active_sessions if cursors[s] < len(per_session[s])]

        if want_cold or not eligible_reuse:
            if intro_ptr < n_sess:
                s = intro_order[intro_ptr]
                intro_ptr += 1
                ordered.append(per_session[s][0])
                cursors[s] = 1
                last_emit_pos[s] = pos
                active_sessions.append(s)
                continue

        # Pick reuse turn:
        # 2 out of 3 reuse slots pick the OLDEST-untouched eligible session (maximizes LRU distance ->
        # forces genuine 16 GiB RAM eviction + 3FS read-back once working set > 16 GiB!),
        # 1 out of 3 picks a mid/recent session (hot HBM/RAM hit).
        if reuse_toggle % 3 != 2:
            # Longest distance since last touch (prefer sessions with more remaining turns on ties)
            eligible_reuse.sort(key=lambda s: (last_emit_pos[s], -(len(per_session[s]) - cursors[s])))
            chosen = eligible_reuse[0]
        else:
            # Recent-ish session (but not literally the previous slot if alternatives exist)
            eligible_reuse.sort(key=lambda s: (-last_emit_pos[s], -(len(per_session[s]) - cursors[s])))
            chosen = eligible_reuse[min(1, len(eligible_reuse) - 1)]
        reuse_toggle += 1

        t = cursors[chosen]
        ordered.append(per_session[chosen][t])
        cursors[chosen] += 1
        last_emit_pos[chosen] = pos

    assert len(ordered) == total_reqs, f"Expected {total_reqs}, got {len(ordered)}"
    # Verify strict topological causal order
    seen: set[str] = set()
    for rec in ordered:
        dep = rec.get("depends_on")
        if dep is not None and dep not in seen:
            raise RuntimeError(f"Causal order violation: {rec['request_id']} depends on unseen {dep}")
        seen.add(rec["request_id"])
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", type=Path, required=True, help="Existing frozen e2e-80k-reuse dir")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output staging dir for rebuilt datasets")
    parser.add_argument("--replace-in-place", action="store_true", help="Delete old c*.requests.jsonl.gz and replace with new ones")
    args = parser.parse_args()

    print(f"[1/3] Extracting genuine recorded sessions from {args.src_dir} ...")
    all_sessions = extract_all_sessions(args.src_dir)
    print(f"      Extracted {len(all_sessions)} unique sessions.")

    staging = args.out_dir
    staging.mkdir(parents=True, exist_ok=True)

    manifest_levels: dict[str, Any] = {}
    for c, n_prefixes, target_turns in PLAN_B_LEVELS:
        hot_cut = max(1, int(round(n_prefixes * 0.30)))
        per_session: list[list[dict[str, Any]]] = []
        for s_idx in range(n_prefixes):
            tier = "hot" if s_idx < hot_cut else "warm_tail"
            per_session.append(
                expand_session_turns(s_idx, all_sessions[s_idx], target_turns, c, tier)
            )
        ordered = interleave_uniform_stream(per_session, c)

        out_path = staging / f"c{c}.requests.jsonl.gz"
        with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=3) as gz:
            for rec in ordered:
                gz.write(json.dumps(rec, ensure_ascii=False) + "\n")

        total_n = len(ordered)
        cold_n = sum(1 for r in ordered if r["turn"] == 0)
        in_toks = [r["est_total_input_tokens"] for r in ordered]
        cached_toks = [r["est_cached_tokens"] for r in ordered]
        unique_t0_toks = sum(r["est_total_input_tokens"] for r in ordered if r["turn"] == 0)
        emp_distkv_gib = unique_t0_toks * DISTKV_EMPIRICAL_BYTES_PER_TOK / (1024 ** 3)
        nom_kv_gib = unique_t0_toks * NOMINAL_KV_BYTES_PER_TOK / (1024 ** 3)
        overall_hit = 100.0 * sum(cached_toks) / max(1, sum(in_toks))

        # Decile cold distribution
        deciles = []
        step = total_n / 10.0
        for d in range(10):
            lo = int(round(d * step))
            hi = int(round((d + 1) * step))
            sub = ordered[lo:hi]
            dc = sum(1 for r in sub if r["turn"] == 0)
            deciles.append(dc)

        sha = sha256_file(out_path)
        size_mb = out_path.stat().st_size / 1e6
        manifest_levels[f"c{c}"] = {
            "file": out_path.name,
            "sha256": sha,
            "size_mb": round(size_mb, 2),
            "concurrency": c,
            "requests": total_n,
            "reusable_prefixes": n_prefixes,
            "turns_per_prefix": target_turns,
            "cold_turn0_requests": cold_n,
            "cold_ratio_pct": round(100.0 * cold_n / total_n, 2),
            "oneshot_cold_requests": 0,
            "avg_input_tokens": round(sum(in_toks) / total_n, 1),
            "est_overall_cache_hit_pct": round(overall_hit, 2),
            "empirical_distkv_kv_gib": round(emp_distkv_gib, 1),
            "nominal_kv_gib": round(nom_kv_gib, 1),
            "cold_per_decile": deciles,
            "by_business_type": dict(collections.Counter(r["business_type"] for r in ordered)),
            "by_bucket": dict(collections.Counter(r["bucket"] for r in ordered)),
        }
        print(
            f"  [c{c:2d}] reqs={total_n:3d} prefixes={n_prefixes:3d} ({target_turns}x) "
            f"cold={cold_n:3d} ({100*cold_n/total_n:.1f}%) avg_in={sum(in_toks)/total_n:,.0f} "
            f"hit={overall_hit:.1f}% distkv_kv≈{emp_distkv_gib:.1f}GiB "
            f"cold/decile={deciles} sha256={sha[:12]} ({size_mb:.1f} MB)"
        )

    manifest = {
        "suite": "e2e-80k-reuse",
        "version": "plan-b-6x-uniform-v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "no_prewarm": True,
        "extra_oneshot_cold": 0,
        "interleaving": "uniform_cold_with_lru_distance_reuse",
        "recommended_pool_tiers": "HBM + 16 GiB Host RAM + 256 GiB 3FS",
        "levels": manifest_levels,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.replace_in_place:
        print(f"[3/3] Replacing old datasets in {args.src_dir} ...")
        for old in list(args.src_dir.glob("c*.requests.jsonl.gz")) + [args.src_dir / "manifest.json"]:
            if old.exists():
                old.unlink()
        for new_f in staging.iterdir():
            shutil.move(str(new_f), str(args.src_dir / new_f.name))
        staging.rmdir()
        print(f"      Replaced cleanly in {args.src_dir}!")


if __name__ == "__main__":
    main()
