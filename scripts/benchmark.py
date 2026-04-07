"""
Benchmark script for the Semantic LLM Cache.

Measures:
- Cache hit rate (exact + semantic)
- P50 / P95 / P99 latency (hit vs miss)
- Estimated cost reduction vs raw LLM calls

Usage:
    # Run against local dev server
    python scripts/benchmark.py --url http://localhost:8000 --rounds 100

    # Run with a custom prompt file
    python scripts/benchmark.py --prompts scripts/sample_prompts.json
"""

import argparse
import asyncio
import json
import time
import statistics
from pathlib import Path

import httpx

# ── Sample prompts (semantically clustered to test similarity matching) ───────
DEFAULT_PROMPTS = [
    # Cluster 1 — gradient descent variants
    "What is gradient descent?",
    "Explain gradient descent in machine learning",
    "How does gradient descent work?",
    "Can you describe the gradient descent algorithm?",
    "What does gradient descent do in neural networks?",
    # Cluster 2 — transformers
    "What is a transformer model?",
    "Explain how transformer architecture works",
    "How do transformers work in NLP?",
    "What are transformer models used for?",
    # Cluster 3 — entirely unique prompts (should mostly miss)
    "Write a haiku about databases",
    "What is the capital of Mongolia?",
    "Explain the CAP theorem",
    "What is a Bloom filter?",
    "How does consistent hashing work?",
]


async def send_query(
    client: httpx.AsyncClient,
    url: str,
    prompt: str,
    namespace: str = "benchmark",
) -> dict:
    t0 = time.perf_counter()
    resp = await client.post(
        f"{url}/query",
        json={"prompt": prompt, "namespace": namespace},
        timeout=120,
    )
    wall_ms = (time.perf_counter() - t0) * 1000
    data = resp.json()
    data["wall_ms"] = round(wall_ms, 2)
    return data


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    return round(sorted_data[min(idx, len(sorted_data) - 1)], 2)


async def run_benchmark(url: str, prompts: list[str], rounds: int) -> None:
    print(f"\n{'='*60}")
    print(f"  Semantic LLM Cache — Benchmark")
    print(f"  Target : {url}")
    print(f"  Prompts: {len(prompts)} unique  |  Rounds: {rounds}")
    print(f"{'='*60}\n")

    # Flush cache before starting
    async with httpx.AsyncClient() as c:
        await c.delete(f"{url}/cache/flush", params={"namespace": "benchmark"})
    print("Cache flushed. Starting benchmark...\n")

    results = []
    hit_exact = 0
    hit_semantic = 0
    misses = 0

    async with httpx.AsyncClient() as client:
        for round_num in range(1, rounds + 1):
            # Cycle through prompts (later rounds hit cache)
            prompt = prompts[(round_num - 1) % len(prompts)]
            data = await send_query(client, url, prompt)

            results.append(data)
            if data.get("cache_hit"):
                score = data.get("similarity_score", 1.0)
                if score == 1.0:
                    hit_exact += 1
                else:
                    hit_semantic += 1
            else:
                misses += 1

            status = "HIT " if data.get("cache_hit") else "MISS"
            score_str = f"sim={data.get('similarity_score', 'N/A'):.3f}" if data.get("similarity_score") else "      "
            print(f"  Round {round_num:>3}  [{status}]  {score_str}  {data['wall_ms']:>7.1f}ms  {prompt[:45]}")

    # ── Stats ────────────────────────────────────────────────────────────────
    total = len(results)
    hit_total = hit_exact + hit_semantic
    hit_rate = hit_total / total * 100

    hit_latencies   = [r["wall_ms"] for r in results if r.get("cache_hit")]
    miss_latencies  = [r["wall_ms"] for r in results if not r.get("cache_hit")]
    all_latencies   = [r["wall_ms"] for r in results]

    avg_miss_ms  = statistics.mean(miss_latencies)  if miss_latencies  else 0
    avg_hit_ms   = statistics.mean(hit_latencies)   if hit_latencies   else 0
    avg_total_ms = statistics.mean(all_latencies)

    # Estimated savings: compare avg total latency vs avg miss latency (baseline)
    savings_pct = ((avg_miss_ms - avg_total_ms) / avg_miss_ms * 100) if avg_miss_ms else 0

    print(f"\n{'─'*60}")
    print(f"  RESULTS")
    print(f"{'─'*60}")
    print(f"  Total requests  : {total}")
    print(f"  Cache hits      : {hit_total}  ({hit_rate:.1f}%)")
    print(f"    ↳ exact match : {hit_exact}")
    print(f"    ↳ semantic    : {hit_semantic}")
    print(f"  Cache misses    : {misses}")
    print()
    print(f"  Latency — cache HIT")
    print(f"    P50 : {percentile(hit_latencies, 50):>8.1f} ms")
    print(f"    P95 : {percentile(hit_latencies, 95):>8.1f} ms")
    print(f"    P99 : {percentile(hit_latencies, 99):>8.1f} ms")
    print()
    print(f"  Latency — cache MISS (LLM call)")
    print(f"    P50 : {percentile(miss_latencies, 50):>8.1f} ms")
    print(f"    P95 : {percentile(miss_latencies, 95):>8.1f} ms")
    print(f"    P99 : {percentile(miss_latencies, 99):>8.1f} ms")
    print()
    print(f"  Avg hit latency  : {avg_hit_ms:>8.1f} ms")
    print(f"  Avg miss latency : {avg_miss_ms:>8.1f} ms")
    print(f"  Avg total latency: {avg_total_ms:>8.1f} ms")
    print()
    print(f"  Estimated latency reduction : {savings_pct:.1f}%")
    print(f"  (compared to calling LLM every time)")
    print(f"{'─'*60}\n")

    # Save raw results
    out_path = Path("scripts/benchmark_results.json")
    out_path.write_text(json.dumps({
        "summary": {
            "total": total,
            "hit_rate_pct": round(hit_rate, 2),
            "hit_exact": hit_exact,
            "hit_semantic": hit_semantic,
            "misses": misses,
            "avg_hit_ms": round(avg_hit_ms, 2),
            "avg_miss_ms": round(avg_miss_ms, 2),
            "latency_savings_pct": round(savings_pct, 2),
        },
        "raw": results,
    }, indent=2))
    print(f"  Raw results saved to {out_path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the Semantic LLM Cache")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL of the cache server")
    parser.add_argument("--rounds", type=int, default=50, help="Number of requests to send")
    parser.add_argument("--prompts", type=str, default=None, help="Path to JSON array of prompt strings")
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = json.loads(Path(args.prompts).read_text())

    asyncio.run(run_benchmark(args.url, prompts, args.rounds))


if __name__ == "__main__":
    main()
