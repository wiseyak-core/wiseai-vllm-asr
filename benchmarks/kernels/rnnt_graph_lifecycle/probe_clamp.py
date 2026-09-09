"""Is the frames-vs-num_frames clamp divergence reachable through decode()?

An inactive lane gathers `frame.clamp(max=BOUND)`. Eager's BOUND is the true
frame count; the graph's used to be the bucket width. They differ only for a
lane that is inactive while the loop still runs, and only matter if that lane's
buffer is saturated so the write lands inside the returned range.
"""
import sys
import torch

sys.path.insert(0, "/home/bumblebee/test_infer_data/vllm-asr-support")
from vllm.model_executor.models.indic_conformer_rnnt import RNNTGreedyDecoder

DEV = "cuda"


def build(seed, blank_bias, max_symbols):
    torch.manual_seed(seed)
    d = RNNTGreedyDecoder(
        encoder_hidden=64, pred_hidden=32, joint_hidden=32, num_layers=2,
        block_size=256, num_languages=22, max_symbols=max_symbols,
    )
    torch.nn.init.normal_(d.joint.head_weight, std=0.2)
    torch.nn.init.normal_(d.joint.head_bias, std=0.2)
    d.joint.head_bias.data[:, 256] += blank_bias
    return d.eval().float().to(DEV)


# Instrument the eager loop: can `written` ever reach capacity while any lane is
# still active? That is the only state in which the clamp bound is observable.
for max_symbols in (1, 2, 10):
    for bias in (-8.0, -20.0):
        d = build(3, bias, max_symbols)
        batch, frames = 6, 32
        torch.manual_seed(99)
        enc = torch.randn(batch, frames, 64, device=DEV)
        lengths = torch.tensor([32, 32, 5, 18, 32, 1], device=DEV)
        langs = torch.tensor([4] * batch, device=DEV)

        capacity = frames * max_symbols
        # Re-run the eager loop by hand, watching for saturation-while-active.
        projected = d.joint.encoder_proj(enc)
        head = d.joint.gather_head(langs)
        frame = torch.zeros(batch, dtype=torch.long, device=DEV)
        symbols = torch.zeros(batch, dtype=torch.long, device=DEV)
        prev = torch.full((batch,), d.global_blank_id, dtype=torch.long, device=DEV)
        pred, state = d.prediction(prev, None)
        written = torch.zeros(batch, dtype=torch.long, device=DEV)
        lane = torch.arange(batch, device=DEV)
        hazard = 0
        for step in range(frames * (1 + max_symbols)):
            active = frame < lengths
            if not bool(active.any()):
                break
            # The hazard: a lane at capacity whose frame pointer has stopped,
            # while some other lane keeps the loop running.
            saturated = written >= capacity
            if bool((saturated & ~active).any()) and bool(active.any()):
                hazard += 1
            cur = projected[lane, frame.clamp(max=frames - 1)]
            best = d.joint(cur, pred, head).argmax(dim=-1)
            emit = active & (best != d.local_blank_id) & (symbols < d.max_symbols)
            written = written + emit.long()
            frame = frame + (~emit & active).long()
            symbols = torch.where(emit, symbols + 1, torch.zeros_like(symbols))
            np_, ns = d.prediction(best, state)
            keep = emit.unsqueeze(-1)
            pred = torch.where(keep, np_, pred)
            state = (torch.where(keep.unsqueeze(0), ns[0], state[0]),
                     torch.where(keep.unsqueeze(0), ns[1], state[1]))
        print(f"max_symbols={max_symbols:2d} bias={bias:6.1f} capacity={capacity:4d} "
              f"max_written={int(written.max())} hazard_steps={hazard}")
