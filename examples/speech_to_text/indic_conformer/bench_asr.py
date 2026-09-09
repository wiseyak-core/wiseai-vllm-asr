# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end IndicConformer transcription benchmark against a running server.

Reports rtfx (audio seconds transcribed per wall second) alongside latency
percentiles, and writes every transcript so two runs can be compared for exact
agreement — which is what a decoder change has to demonstrate.

Every request uses a **distinct** audio file. The transcription endpoint caches
multimodal embeddings by hash, so re-posting the same wav measures the cache
(~6 ms) rather than the model.

Usage:
    python bench_asr.py --n 64 --concurrency 8 --out run_eager.json
    python bench_asr.py --compare run_eager.json run_graph.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from pathlib import Path

import soundfile as sf

FLEURS = Path("/home/bumblebee/test_infer_data/fleurs_ne_np_test/unpacked")


def load_samples(root: Path, limit: int) -> list[dict]:
    with open(root / "metadata.tsv", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))[:limit]
    samples = []
    for row in rows:
        path = root / row["file_name"]
        info = sf.info(str(path))
        seconds = info.frames / info.samplerate
        samples.append(
            dict(
                name=path.name,
                payload=path.read_bytes(),
                seconds=seconds,
                reference=row["transcription"],
            )
        )
    return samples


async def transcribe(session, url: str, model: str, sample: dict) -> dict:
    import aiohttp

    form = aiohttp.FormData()
    form.add_field(
        "file", sample["payload"], filename=sample["name"], content_type="audio/wav"
    )
    form.add_field("model", model)
    form.add_field("language", "ne")
    form.add_field("response_format", "json")
    start = time.perf_counter()
    async with session.post(url, data=form) as response:
        body = await response.json()
    return dict(
        name=sample["name"],
        seconds=sample["seconds"],
        latency=time.perf_counter() - start,
        text=body.get("text", ""),
        reference=sample["reference"],
    )


async def run(args) -> dict:
    import aiohttp

    samples = load_samples(Path(args.data), args.n)
    url = f"{args.base_url}/v1/audio/transcriptions"
    semaphore = asyncio.Semaphore(args.concurrency)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=args.timeout)
    ) as session:

        async def guarded(sample):
            async with semaphore:
                return await transcribe(session, url, args.model, sample)

        # One untimed warm request so server-side lazy init is not in the numbers.
        await guarded(samples[0])
        start = time.perf_counter()
        results = await asyncio.gather(*(guarded(s) for s in samples))
        wall = time.perf_counter() - start

    latencies = sorted(r["latency"] for r in results)
    audio = sum(r["seconds"] for r in results)
    return dict(
        requests=len(results),
        concurrency=args.concurrency,
        wall_s=round(wall, 3),
        audio_s=round(audio, 1),
        rtfx=round(audio / wall, 1),
        mean_ms=round(statistics.mean(latencies) * 1000, 1),
        p50_ms=round(latencies[len(latencies) // 2] * 1000, 1),
        p95_ms=round(latencies[int(len(latencies) * 0.95)] * 1000, 1),
        p99_ms=round(latencies[int(len(latencies) * 0.99)] * 1000, 1),
        # A dead engine still answers 200, with an empty transcript. Counting
        # those is the difference between a speedup and a measurement of
        # failed requests.
        empty=sum(1 for r in results if not r["text"].strip()),
        results=results,
    )


def compare(left: str, right: str) -> int:
    a, b = json.load(open(left)), json.load(open(right))
    print(f"{'metric':<12} {Path(left).stem:>16} {Path(right).stem:>16}")
    for key in ("requests", "wall_s", "rtfx", "mean_ms", "p50_ms", "p95_ms",
                "p99_ms", "empty"):
        print(f"{key:<12} {a.get(key, '-'):>16} {b.get(key, '-'):>16}")
    by_name = {r["name"]: r["text"] for r in b["results"]}
    mismatched = [
        r["name"] for r in a["results"] if by_name.get(r["name"]) != r["text"]
    ]
    empty = [r["name"] for r in b["results"] if not r["text"].strip()]
    print(f"\ntranscripts: {len(a['results']) - len(mismatched)}"
          f"/{len(a['results'])} identical")
    for name in mismatched[:5]:
        print(f"  DIFFER {name}")
    if empty:
        print(f"EMPTY: {len(empty)} transcript(s) came back blank — a dead "
              f"engine still returns HTTP 200")
    return 1 if mismatched or empty else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8311")
    parser.add_argument("--model", default="indicconformer")
    parser.add_argument("--data", default=str(FLEURS))
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()

    if args.compare:
        return compare(*args.compare)

    summary = asyncio.run(run(args))
    print(
        f"requests={summary['requests']} concurrency={summary['concurrency']} "
        f"wall={summary['wall_s']}s audio={summary['audio_s']}s "
        f"rtfx={summary['rtfx']} mean={summary['mean_ms']}ms "
        f"p50={summary['p50_ms']}ms p95={summary['p95_ms']}ms "
        f"p99={summary['p99_ms']}ms empty={summary['empty']}"
    )
    if args.out:
        json.dump(summary, open(args.out, "w"), ensure_ascii=False, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
