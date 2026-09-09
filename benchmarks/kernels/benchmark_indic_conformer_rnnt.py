# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark IndicConformer RNN-T greedy decoding: eager loop vs CUDA graph.

Measures decode latency, host-side launch API calls, CPU self time and device
time for both paths, and asserts the emitted token ids are identical.

Each (mode, batch) is measured in its own subprocess, so a capture never shares
a process with an already-initialised CUPTI.

The graph path replays one captured decode step per iteration from a host loop,
so its launch count is one per step rather than one per kernel per step.

Usage:
    python benchmarks/kernels/benchmark_indic_conformer_rnnt.py
    python benchmarks/kernels/benchmark_indic_conformer_rnnt.py --frames 300
"""

import argparse
import json
import subprocess
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

from vllm.model_executor.models.indic_conformer_rnnt import RNNTGreedyDecoder

# IndicConformer-600m geometry.
GEOMETRY = dict(
    encoder_hidden=1024,
    pred_hidden=640,
    joint_hidden=640,
    num_layers=2,
    block_size=256,
    num_languages=22,
    max_symbols=10,
)


def build(seed: int, blank_bias: float) -> RNNTGreedyDecoder:
    torch.manual_seed(seed)
    decoder = RNNTGreedyDecoder(**GEOMETRY)
    torch.nn.init.normal_(decoder.joint.head_weight, std=0.02)
    torch.nn.init.normal_(decoder.joint.head_bias, std=0.02)
    # Untouched random heads almost never pick the blank, which saturates every
    # frame at `max_symbols` and is not what real audio does. Bias the blank so
    # the emission rate lands near one token per frame.
    decoder.joint.head_bias.data[:, GEOMETRY["block_size"]] += blank_bias
    return decoder.cuda().float().eval()


def inputs(batch: int, frames: int):
    torch.manual_seed(batch * 131 + frames)
    return (
        torch.randn(batch, frames, GEOMETRY["encoder_hidden"], device="cuda"),
        torch.full((batch,), frames, dtype=torch.long, device="cuda"),
        torch.full((batch,), 3, dtype=torch.long, device="cuda"),
    )


def latency_ms(fn, iters: int = 10, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000.0


LAUNCH_APIS = {
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cudaGraphLaunch",
    "cudaMemcpyAsync",
"cudaMemsetAsync",
}


def profile_once(fn, iters: int = 5) -> dict:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    events = prof.key_averages()
    device_time = sum(getattr(e, "self_device_time_total", 0) or 0 for e in events)
    return dict(
        cpu_ms=sum(e.self_cpu_time_total for e in events) / 1000.0 / iters,
        device_ms=device_time / 1000.0 / iters,
        launch_api_calls=sum(e.count for e in events if e.key in LAUNCH_APIS) / iters,
        device_ops=sum(
            e.count for e in events
            if (getattr(e, "self_device_time_total", 0) or 0) > 0
        ) / iters,
    )


def run_mode(mode: str, batches: list[int], frames: int, blank_bias: float) -> list[dict]:
    rows = []
    for batch in batches:
        decoder = build(batch, blank_bias)
        encoded, lengths, languages = inputs(batch, frames)

        if mode == "graph":
            # Pre-capture, exactly as the server does at warmup. Capture never
            # happens from `decode`, so it also lands before any profiling
            # starts — see the module docstring.
            decoder.use_cuda_graph = True
            captured = decoder.precapture_graphs(
                [(batch, frames)], encoded.device
            )
            assert captured == 1, "benchmark measured the eager fallback"

        def call():
            return decoder.decode(encoded, lengths, languages)

        hypotheses = call()
        torch.cuda.synchronize()

        row = dict(
            mode=mode,
            batch=batch,
            emitted=int(sum(len(h) for h in hypotheses)),
            tokens=[h.tolist() for h in hypotheses],
            latency_ms=round(latency_ms(call), 3),
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        )
        row.update(profile_once(call))
        rows.append(row)
        del decoder
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--mode", choices=["eager", "graph"])
    parser.add_argument("--blank-bias", type=float, default=0.8)
    parser.add_argument("--out")
    args = parser.parse_args()

    if args.mode:
        rows = run_mode(args.mode, args.batches, args.frames, args.blank_bias)
        print(json.dumps(rows))
        return 0

    results = {"eager": [], "graph": []}
    for mode in ("eager", "graph"):
        for batch in args.batches:
            completed = subprocess.run(
                [sys.executable, __file__, "--mode", mode,
                 "--frames", str(args.frames), "--batches", str(batch),
                 "--blank-bias", str(args.blank_bias)],
                capture_output=True, text=True, check=True,
            )
            results[mode] += json.loads(completed.stdout.strip().splitlines()[-1])

    header = (
        f"{'batch':>5} {'eager ms':>9} {'graph ms':>9} {'speedup':>8} "
        f"{'cpu ms old→new':>18} {'launch API old→new':>21} "
        f"{'device ms old→new':>19} {'ids':>10}"
    )
    print(f"\nIndicConformer RNN-T greedy decode, {args.frames} encoder frames")
    print(header)
    print("-" * len(header))
    table = []
    for old, new in zip(results["eager"], results["graph"]):
        identical = old["tokens"] == new["tokens"]
        speedup = old["latency_ms"] / new["latency_ms"]
        print(
            f"{old['batch']:>5} {old['latency_ms']:>9.2f} {new['latency_ms']:>9.2f} "
            f"{speedup:>7.2f}x "
            f"{old['cpu_ms']:>8.1f} → {new['cpu_ms']:<7.1f} "
            f"{old['launch_api_calls']:>9.0f} → {new['launch_api_calls']:<9.0f} "
            f"{old['device_ms']:>8.1f} → {new['device_ms']:<8.1f} "
            f"{'identical' if identical else 'DIFFER':>10}"
        )
        row = {k: v for k, v in old.items() if k != "tokens"}
        table.append(dict(
            batch=old["batch"], identical=identical, speedup=round(speedup, 2),
            eager=row,
            graph={k: v for k, v in new.items() if k != "tokens"},
        ))
    if args.out:
        json.dump(table, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")
    if not all(entry["identical"] for entry in table):
        print("\nFAIL: token ids diverged", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
