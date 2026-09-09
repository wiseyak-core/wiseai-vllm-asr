"""Does a PLAIN torch CUDA graph (no conditional node) survive empty_cache?

If yes, the gap is specific to the driver-API body subgraph: torch's allocator
bookkeeping covers the graphs torch itself captured, but not nodes added behind
its back. That tells us whether the fix is "make the body allocation-free" or
"make torch aware of the body's allocations".
"""
import torch
DEV = "cuda:0"
w = torch.randn(512, 512, device=DEV)
x = torch.randn(512, 512, device=DEV)
out = torch.zeros(512, 512, device=DEV)
for _ in range(3):
    out.copy_(torch.relu(x @ w) * 1.5)   # allocates temporaries, like _body()
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out.copy_(torch.relu(x @ w) * 1.5)
g.replay(); torch.cuda.synchronize()
torch.cuda.empty_cache()
try:
    for _ in range(5):
        g.replay(); torch.cuda.synchronize()
    print("PLAIN GRAPH SURVIVED empty_cache")
except Exception as e:
    print(f"PLAIN GRAPH DIED: {type(e).__name__}")
