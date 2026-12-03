#!/usr/bin/env python3
"""Standardized End-to-End Benchmark Runner (NO Prewarm, Strict Per-Token TPOT, Causal Queue).

Key properties:
  1. NO Prewarm phase, NO steady-window slicing: 100% of requests from #1 to #N are scored end-to-end.
  2. Strict causal dependency queue with ZERO artificial sleep: maintains `C` concurrent slots
     100% saturated while ensuring Turn k+1 of a session only becomes eligible after Turn k completes.
  3. Strict Per-Token TPOT (never per-SSE-chunk): requires `stream_options={"include_usage": True}`
     and computes `TPOT = (t_end - t_first_token) * 1000 / max(1, usage.completion_tokens - 1)`.
     Records exact `usage_coverage_pct` so auditors can verify 100% per-token accounting.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def flush_engine_caches(flush_urls: list[str], timeout_s: float = 30.0) -> list[dict[str, Any]]:
    """Original HBM KV cache flush flow: POST /flush_cache to each SGLang P/D endpoint."""
    report: list[dict[str, Any]] = []
    for ep in flush_urls:
        url = f"{ep.rstrip('/')}/flush_cache"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace").strip()
                item = {"endpoint": ep, "status": resp.status, "ok": True, "elapsed_s": round(time.perf_counter() - t0, 3), "body": body[:120]}
                print(f"  [flush_cache] {ep} -> HTTP {resp.status} ({item['elapsed_s']}s)", flush=True)
        except Exception as exc:
            item = {"endpoint": ep, "status": None, "ok": False, "elapsed_s": round(time.perf_counter() - t0, 3), "error": repr(exc)}
            print(f"  [flush_cache] WARN {ep} failed: {exc}", flush=True)
        report.append(item)
    return report


def clear_threefs_online(clear_url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    """Call DistKV Controller online 3FS clear endpoint (POST /admin/threefs/clear) without restarting."""
    t0 = time.perf_counter()
    req = urllib.request.Request(clear_url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    data["elapsed_s"] = round(time.perf_counter() - t0, 4)
    print(
        f"  [clear_3fs_online] epoch={data.get('epoch')} cleared={data.get('cleared_objects')} "
        f"retiring={data.get('retiring_objects')} freed_bytes={data.get('freed_bytes')} "
        f"used_after={data.get('used_bytes_after')} ({data['elapsed_s']}s)",
        flush=True,
    )
    return data


def fetch_threefs_stats(stats_url: str, timeout_s: float = 10.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(stats_url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        print(f"  [threefs_stats] WARN {stats_url} failed: {exc}", flush=True)
        return None


def fetch_distkv_pool_metrics(metrics_url: str, timeout_s: float = 10.0) -> dict[str, float]:
    wanted_prefixes = (
        "distkv_pool_used_bytes",
        "distkv_pool_capacity_bytes",
        "distkv_pool_evict",
        "distkv_threefs_",
        "distkv_spill_",
        "distkv_restore_",
    )
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                if any(line.startswith(pref) for pref in wanted_prefixes):
                    parts = line.rsplit(" ", 1)
                    if len(parts) == 2:
                        try:
                            out[parts[0]] = float(parts[1])
                        except ValueError:
                            pass
    except Exception as exc:
        print(f"  [pool_metrics] WARN {metrics_url} failed: {exc}", flush=True)
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)


def send_stream_request(url: str, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req_body = dict(body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}
    payload = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_submit = time.perf_counter()
    t_first = None
    sse_chunks = 0
    usage_completion: int | None = None
    usage_prompt: int | None = None
    usage_cached: int | None = None
    try:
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
                    if "completion_tokens" in usage and usage["completion_tokens"] is not None:
                        usage_completion = int(usage["completion_tokens"])
                    if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
                        usage_prompt = int(usage["prompt_tokens"])
                    ptd = usage.get("prompt_tokens_details") or {}
                    if "cached_tokens" in ptd and ptd["cached_tokens"] is not None:
                        usage_cached = int(ptd["cached_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content")
                    if content:
                        if t_first is None:
                            t_first = time.perf_counter()
                        sse_chunks += 1
        t_end = time.perf_counter()
        if usage_completion is None or usage_completion <= 0:
            return {
                "success": False,
                "t_submit": t_submit,
                "t_first": t_first or t_end,
                "t_end": t_end,
                "ttft_s": (t_first - t_submit) if t_first is not None else (t_end - t_submit),
                "e2e_s": t_end - t_submit,
                "tpot_ms": 0.0,
                "output_tokens": 0,
                "prompt_tokens": usage_prompt or 0,
                "cached_tokens": usage_cached,
                "sse_chunks": sse_chunks,
                "usage_reported": usage_completion is not None,
                "error": "missing_or_zero_usage_completion_tokens",
            }
        ttft = (t_first - t_submit) if t_first is not None else (t_end - t_submit)
        decode_time = max(0.0, t_end - (t_first if t_first is not None else t_submit))
        # Strict Per-Token TPOT (never per-SSE-chunk!)
        tpot_ms = (decode_time * 1000.0 / max(1, usage_completion - 1)) if usage_completion > 1 else 0.0
        return {
            "success": True,
            "t_submit": t_submit,
            "t_first": t_first or t_end,
            "t_end": t_end,
            "ttft_s": ttft,
            "e2e_s": t_end - t_submit,
            "tpot_ms": tpot_ms,
            "output_tokens": usage_completion,
            "prompt_tokens": usage_prompt or 0,
            "cached_tokens": usage_cached,
            "sse_chunks": sse_chunks,
            "usage_reported": True,
            "error": None,
        }
    except Exception as exc:
        t_end = time.perf_counter()
        return {
            "success": False,
            "t_submit": t_submit,
            "t_first": t_end,
            "t_end": t_end,
            "ttft_s": t_end - t_submit,
            "e2e_s": t_end - t_submit,
            "tpot_ms": 0.0,
            "output_tokens": 0,
            "prompt_tokens": 0,
            "cached_tokens": None,
            "sse_chunks": sse_chunks,
            "usage_reported": False,
            "error": repr(exc),
        }


def load_dataset(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_causal_e2e(
    url: str,
    records: list[dict[str, Any]],
    concurrency: int,
    timeout_s: float,
    model_override: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run all records with C concurrent workers following exact dataset stream order while respecting `depends_on` (0ms sleep)."""
    pending: list[dict[str, Any]] = list(records)
    finished_ids: set[str] = set()
    total = len(records)
    results: list[dict[str, Any]] = []
    cond = threading.Condition()
    in_flight = 0
    done_cnt = 0

    t0 = time.perf_counter()

    def pop_next_eligible() -> dict[str, Any] | None:
        for idx, rec in enumerate(pending):
            dep = rec.get("depends_on")
            if dep is None or dep in finished_ids:
                return pending.pop(idx)
        return None

    def worker() -> None:
        nonlocal in_flight, done_cnt
        while True:
            with cond:
                rec = pop_next_eligible()
                while rec is None and (done_cnt + in_flight) < total:
                    if not pending:
                        return
                    cond.wait(timeout=0.5)
                    rec = pop_next_eligible()
                if rec is None:
                    return
                in_flight += 1

            body = dict(rec["body"])
            if model_override:
                body["model"] = model_override
            res = send_stream_request(url, body, timeout_s)
            res["request_id"] = rec["request_id"]
            res["session_id"] = rec.get("session_id")
            res["turn"] = rec.get("turn", 0)
            res["traffic_kind"] = rec.get("traffic_kind", "unknown")
            res["business_type"] = rec.get("business_type", "unknown")
            res["bucket"] = rec.get("bucket", "unknown")
            res["tier"] = rec.get("tier", "unknown")
            res["est_total_input_tokens"] = rec.get("est_total_input_tokens", 0)
            res["est_cached_tokens"] = rec.get("est_cached_tokens", 0)

            with cond:
                in_flight -= 1
                done_cnt += 1
                finished_ids.add(rec["request_id"])
                results.append(res)
                if done_cnt % max(1, total // 10) == 0 or done_cnt == total:
                    ok_now = sum(1 for r in results if r["success"])
                    print(
                        f"  [e2e C={concurrency}] {done_cnt}/{total} done "
                        f"(ok={ok_now}, elapsed={time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                cond.notify_all()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    wall = max(1e-6, time.perf_counter() - t0)
    return results, wall


def summarize(results: list[dict[str, Any]], wall: float, concurrency: int, dataset_name: str) -> dict[str, Any]:
    ok = [r for r in results if r["success"]]
    errs = [r for r in results if not r["success"]]
    tot_out = sum(r["output_tokens"] for r in ok)
    tot_prompt = sum(r["prompt_tokens"] for r in ok)
    tot_chunks = sum(r["sse_chunks"] for r in ok)
    ttfts = [r["ttft_s"] for r in ok]
    e2es = [r["e2e_s"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["output_tokens"] > 1]

    cached_reported = [r for r in ok if r["cached_tokens"] is not None]
    actual_hit_pct = (
        round(100.0 * sum(r["cached_tokens"] for r in cached_reported) / max(1, sum(r["prompt_tokens"] for r in cached_reported)), 2)
        if cached_reported
        else None
    )
    est_hit_pct = round(
        100.0 * sum(r["est_cached_tokens"] for r in ok) / max(1, sum(r["est_total_input_tokens"] for r in ok)),
        2,
    )

    by_kind: dict[str, Any] = {}
    for k in sorted({r["traffic_kind"] for r in ok}):
        sub = [r for r in ok if r["traffic_kind"] == k]
        sub_tpot = [r["tpot_ms"] for r in sub if r["output_tokens"] > 1]
        by_kind[k] = {
            "count": len(sub),
            "ttft_p50_s": round(percentile([r["ttft_s"] for r in sub], 50), 3),
            "ttft_p95_s": round(percentile([r["ttft_s"] for r in sub], 95), 3),
            "tpot_p50_ms": round(percentile(sub_tpot, 50), 2),
            "avg_output_tokens": round(sum(r["output_tokens"] for r in sub) / max(1, len(sub)), 1),
        }

    return {
        "dataset": dataset_name,
        "concurrency": concurrency,
        "requests": len(results),
        "ok": len(ok),
        "errors": len(errs),
        "wall_s": round(wall, 2),
        "output_tok_s": round(tot_out / wall, 2),
        "input_tok_s": round(tot_prompt / wall, 2),
        "total_output_tokens": tot_out,
        "total_prompt_tokens": tot_prompt,
        "avg_output_tokens": round(tot_out / max(1, len(ok)), 1),
        "avg_prompt_tokens": round(tot_prompt / max(1, len(ok)), 1),
        "avg_tokens_per_sse_chunk": round(tot_out / max(1, tot_chunks), 2),
        "usage_coverage_pct": round(100.0 * sum(1 for r in ok if r["usage_reported"]) / max(1, len(ok)), 2),
        "tpot_basis": "per_token_usage_completion_tokens",
        "ttft_p50_s": round(percentile(ttfts, 50), 3),
        "ttft_p95_s": round(percentile(ttfts, 95), 3),
        "ttft_mean_s": round(sum(ttfts) / max(1, len(ttfts)), 3),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "tpot_mean_ms": round(sum(tpots) / max(1, len(tpots)), 2),
        "per_user_tok_s_p50": round(1000.0 / max(1e-6, percentile(tpots, 50)), 2) if tpots else 0.0,
        "e2e_p50_s": round(percentile(e2es, 50), 2),
        "e2e_p95_s": round(percentile(e2es, 95), 2),
        "actual_cached_hit_pct": actual_hit_pct,
        "est_cached_hit_pct": est_hit_pct,
        "by_kind": by_kind,
        "sample_errors": [e["error"] for e in errs[:5]],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-End No-Prewarm Strict Per-Token Benchmark Runner")
    p.add_argument("--url", default=None)
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--model", default=None, help="Optional served model name override")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-per-req", type=Path, default=None)
    # Cache & online 3FS clear controls
    p.add_argument("--flush-urls", nargs="*", default=[], help="Original HBM flush flow: SGLang P/D base URLs to POST /flush_cache")
    p.add_argument("--clear-3fs-url", default=None, help="DistKV Controller online 3FS clear URL (e.g. http://127.0.0.1:23632/admin/threefs/clear)")
    p.add_argument("--threefs-stats-url", default=None, help="DistKV Controller 3FS stats URL (e.g. http://127.0.0.1:23632/admin/threefs/stats)")
    p.add_argument("--pool-metrics-url", default=None, help="DistKV pool Prometheus /metrics URL (e.g. http://127.0.0.1:23658/metrics)")
    p.add_argument("--clear-only", action="store_true", help="Run flush/clear_3fs only and exit")
    args = p.parse_args()

    cleanup_audit: dict[str, Any] = {}
    if args.flush_urls:
        cleanup_audit["flush_cache"] = flush_engine_caches(args.flush_urls)
    if args.clear_3fs_url:
        cleanup_audit["clear_3fs_online"] = clear_threefs_online(args.clear_3fs_url)
    if args.clear_only:
        print(json.dumps(cleanup_audit, indent=2, ensure_ascii=False), flush=True)
        return

    if not args.url or not args.dataset or not args.concurrency or not args.out_json:
        p.error("--url, --dataset, --concurrency, and --out-json are required unless --clear-only is set")

    pre_3fs = fetch_threefs_stats(args.threefs_stats_url) if args.threefs_stats_url else None
    pre_pool = fetch_distkv_pool_metrics(args.pool_metrics_url) if args.pool_metrics_url else None

    records = load_dataset(args.dataset)
    print(f"Loaded {args.dataset.name}: {len(records)} end-to-end requests (NO prewarm) @ C={args.concurrency}", flush=True)
    results, wall = run_causal_e2e(args.url, records, args.concurrency, args.timeout, args.model)
    summary = summarize(results, wall, args.concurrency, args.dataset.name)
    if cleanup_audit:
        summary["cache_cleanup"] = cleanup_audit
    if args.threefs_stats_url:
        summary["threefs_stats"] = {"pre": pre_3fs, "post": fetch_threefs_stats(args.threefs_stats_url)}
    if args.pool_metrics_url:
        summary["distkv_pool_metrics"] = {"pre": pre_pool, "post": fetch_distkv_pool_metrics(args.pool_metrics_url)}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.out_per_req:
        args.out_per_req.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.out_per_req, "wt", encoding="utf-8", compresslevel=3) as gz:
            for r in results:
                gz.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== END-TO-END RESULT (NO PREWARM, STRICT PER-TOKEN TPOT) ===")
    print(
        f"Output Tok/s: {summary['output_tok_s']} | Input Tok/s: {summary['input_tok_s']} | "
        f"Wall: {summary['wall_s']}s | OK: {summary['ok']}/{summary['requests']}"
    )
    print(
        f"TTFT P50/P95: {summary['ttft_p50_s']}s / {summary['ttft_p95_s']}s | "
        f"TPOT(per-tok) P50/P95: {summary['tpot_p50_ms']}ms / {summary['tpot_p95_ms']}ms "
        f"({summary['per_user_tok_s_p50']} tok/s/user, avg {summary['avg_tokens_per_sse_chunk']} tok/chunk)"
    )
    print(
        f"Avg In/Out: {summary['avg_prompt_tokens']} / {summary['avg_output_tokens']} tok | "
        f"Cache Hit (est/server): {summary['est_cached_hit_pct']}% / {summary['actual_cached_hit_pct']}%"
    )
    for k, v in summary["by_kind"].items():
        print(
            f"  [{k}] n={v['count']} | TTFT P50/P95={v['ttft_p50_s']}s/{v['ttft_p95_s']}s | "
            f"TPOT P50={v['tpot_p50_ms']}ms | avg_out={v['avg_output_tokens']}"
        )


if __name__ == "__main__":
    main()
