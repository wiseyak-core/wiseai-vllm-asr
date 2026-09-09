# SPDX-License-Identifier: Apache-2.0
"""Minimal reproducer for the mid-serving RNN-T CUDA-graph capture crash.

Isolates one factor at a time. Run as:

    python repro_capture.py <variant>

variants:
    baseline        captures back to back, nothing else running (the benchmark's
                    situation, which is known to work)
    concurrent      captures while unrelated CUDA work runs, replaying earlier
                    graphs in between (the serving situation)
    no_gc           `concurrent`, but without the gc.collect() before capture
    private_pool    `concurrent`, but a fresh private pool per capture
    drop_retired    `concurrent`, but superseded states are dropped, not retained
    alloc_churn     `concurrent` plus allocate/free churn between captures

Exit 0 = survived, 1 = reproduced a CUDA error (message on stdout).
"""

import gc
import sys
import traceback

import torch

sys.path.insert(0, "/home/bumblebee/test_infer_data/vllm-asr-support")
sys.path.insert(0, "/home/bumblebee/test_infer_data/vllm-asr-support/tests")

from vllm.model_executor.models import indic_conformer_rnnt_graph as G  # noqa: E402
from vllm.model_executor.models.indic_conformer_rnnt import (  # noqa: E402
    RNNTGreedyDecoder,
)

BLOCK_SIZE = 256
NUM_LANGUAGES = 22
ENCODER_HIDDEN = 64
DEV = torch.device("cuda:0")

# The shapes a live server walks through: scheduler group sizes interleaved with
# growing utterance lengths, so every few decodes forces a new capture.
SHAPES = [
    (1, 100), (2, 100), (3, 140), (1, 260), (4, 180), (2, 300), (5, 120),
    (3, 400), (8, 160), (1, 500), (4, 340), (6, 220), (2, 460), (7, 380),
    (5, 300), (3, 520), (9, 200), (1, 640), (8, 420), (6, 560),
]


def build_decoder(seed=0):
    torch.manual_seed(seed)
    d = RNNTGreedyDecoder(
        encoder_hidden=ENCODER_HIDDEN, pred_hidden=32, joint_hidden=32,
        num_layers=2, block_size=BLOCK_SIZE, num_languages=NUM_LANGUAGES,
        max_symbols=10,
    )
    torch.nn.init.normal_(d.joint.head_weight, std=0.2)
    torch.nn.init.normal_(d.joint.head_bias, std=0.2)
    return d.eval().float().to(DEV)


def background_work(n=40):
    """Stand-in for the engine's other CUDA work on the default stream."""
    a = torch.randn(1024, 1024, device=DEV)
    for _ in range(n):
        a = torch.relu(a @ a.t()) * 0.001


def churn_free(hold: list) -> None:
    """Allocate then free a large regular (non-graph-pool) block."""
    hold.append(torch.randn(256, 1024, 128, device=DEV))
    if len(hold) > 2:
        hold.pop(0)


def precapture_then_churn() -> int:
    """P2's shape: capture everything first, seal, then churn and replay.

    If this survives where `alloc_churn` dies, the trigger is capture-after-free,
    not replay-after-free.
    """
    decoder = build_decoder()
    pool = torch.cuda.graph_pool_handle()
    states = {}
    for batch, frames in SHAPES:
        if batch not in states or frames > states[batch].frames:
            states[batch] = G._GraphState(decoder, batch, max(f for b, f in SHAPES), DEV)
            states[batch].capture(pool=pool)
    torch.cuda.synchronize()
    print(f"  pre-captured {len(states)} graphs, sealing", flush=True)

    hold = []
    for i in range(60):
        background_work()
        churn_free(hold)
        for s in states.values():
            s.reset()
            s.lengths.fill_(50)
            s.slot_limit.fill_(s.frames * decoder.max_symbols - 1)
            s.max_steps.fill_(20)
            s.flag.fill_(1)
            s.graph.replay()
        torch.cuda.synchronize()
        if i % 10 == 0:
            print(f"  [{i:2d}] replayed all {len(states)} graphs ok", flush=True)
    torch.cuda.synchronize()
    print(f"SURVIVED variant=precapture_then_churn graphs={len(states)}")
    return 0


def replay_after_free() -> int:
    """Capture once, then free a large block and replay repeatedly.

    Isolates whether a free alone (no further capture) breaks an existing graph.
    """
    decoder = build_decoder()
    pool = torch.cuda.graph_pool_handle()
    state = G._GraphState(decoder, 4, 320, DEV)
    state.capture(pool=pool)
    hold = []
    for i in range(60):
        background_work()
        churn_free(hold)
        state.reset()
        state.lengths.fill_(50)
        state.slot_limit.fill_(state.frames * decoder.max_symbols - 1)
        state.max_steps.fill_(20)
        state.flag.fill_(1)
        state.graph.replay()
        torch.cuda.synchronize()
    print("SURVIVED variant=replay_after_free")
    return 0


def main(variant: str) -> int:
    if variant == "precapture_then_churn":
        return precapture_then_churn()
    if variant == "replay_after_free":
        return replay_after_free()
    concurrent = variant != "baseline"
    decoder = build_decoder()

    states: dict[int, G._GraphState] = {}
    retired: list = []
    pool = torch.cuda.graph_pool_handle()
    captures = 0
    churn = []

    for i, (batch, frames) in enumerate(SHAPES):
        if concurrent:
            background_work()
        if variant in ("alloc_churn", "private_pool_churn"):
            churn.append(torch.randn(256, 1024, 1024 // 8, device=DEV))
            if len(churn) > 2:
                churn.pop(0)

        state = states.get(batch)
        if state is None or frames > state.frames:
            if state is not None:
                if variant == "drop_retired":
                    del states[batch]
                else:
                    retired.append(state)
            state = G._GraphState(decoder, batch, frames, DEV)
            if variant == "no_gc":
                # capture() calls gc.collect(); emulate its absence by leaving a
                # freshly discarded graph object unreferenced right before.
                _ = torch.cuda.CUDAGraph()
                del _
            cap_pool = torch.cuda.graph_pool_handle() if variant.startswith("private_pool") else pool
            state.capture(pool=cap_pool)
            states[batch] = state
            captures += 1

        # Replay this shape, and every previously captured shape, the way a
        # server interleaves requests across shapes.
        for s in list(states.values()):
            s.reset()
            s.lengths.fill_(min(frames, s.frames))
            s.slot_limit.fill_(s.frames * decoder.max_symbols - 1)
            s.max_steps.fill_(20)
            s.flag.fill_(1)
            s.graph.replay()
        torch.cuda.synchronize()
        print(f"  [{i:2d}] batch={batch} frames={frames} captures={captures} ok", flush=True)

    torch.cuda.synchronize()
    print(f"SURVIVED variant={variant} captures={captures}")
    return 0


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "concurrent"
    gc.enable()
    try:
        sys.exit(main(variant))
    except Exception:
        traceback.print_exc()
        print(f"REPRODUCED variant={variant}")
        sys.exit(1)
