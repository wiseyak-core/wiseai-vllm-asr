# ASR Latency Benchmark — Stage (non-vLLM) vs vLLM

**Date:** 2026-08-31
**Dataset:** FLEURS `ne_np` test, `/home/bumblebee/test_infer_data/fleurs_ne_np_test/unpacked/audio`
**Sample:** 20 wav files (sorted, offset 150 — chosen so none had been sent to either server before)
**Audio:** 236.6 s total, mean 11.8 s, range 4.7–21.9 s
**Method:** sequential, concurrency 1, one warm-up request per endpoint on a separate file (excluded). Timing is `curl %{time_total}` — full end-to-end wall clock including upload and network.

| | Endpoint | Fields |
|---|---|---|
| Stage (non-vLLM) | `POST https://stage-asr.wiseai.wiseyak.com/transcribe-from-stream` | `audio`, `language=nepali`, `output_type=text` |
| vLLM | `POST http://192.168.88.30:8311/v1/audio/transcriptions` | `file`, `model=indicconformer`, `language=ne`, `response_format=json` |

## Results

All 40 requests returned HTTP 200. Times in seconds.

| Metric | Stage (non-vLLM) | vLLM | Ratio |
|---|---|---|---|
| Mean | 0.745 | **0.085** | 8.8× |
| Median | 0.602 | **0.077** | 7.8× |
| p90 | 1.034 | **0.121** | 8.5× |
| Min | 0.133 | 0.053 | |
| Max | 1.045 | 0.143 | |
| Mean RTF (latency ÷ audio) | 0.0721 (~14× realtime) | **0.0076 (~131× realtime)** | 9.5× |
| Throughput (audio-s per wall-s) | 16 | **140** | 8.8× |

**vLLM is ~8–9× faster end-to-end on single-request latency.**

## Observations

- **vLLM latency scales cleanly with audio length** — correlation between request time and audio duration is **0.987** (53 ms at 4.7 s audio → 143 ms at 21.9 s). It behaves like a compute-bound service with a small fixed overhead.
- **Stage latency does not track audio length at all.** Times cluster on three plateaus — ~0.59 s, ~1.03 s, and two outliers at ~0.13 s — regardless of whether the clip is 5 s or 20 s. That pattern looks like a server-side polling / queue tick rather than inference time, so stage's real compute cost is likely well below its measured latency and the 8.8× gap overstates the pure model-speed difference.
- **The vLLM endpoint caches responses.** A repeated request for the same audio returns in ~6 ms instead of ~80 ms (verified: cold 0.080 s, repeat 0.006 s, repeat 0.006 s on the same file). An earlier run of this benchmark was invalidated by this — all files returned ~6 ms on the second pass. **Any future benchmark of this endpoint must use first-touch audio only**, or the numbers measure the cache, not the model. Stage showed no such effect (times were stable across repeat runs).
- **Network paths are not equal:** stage is over WAN + TLS, vLLM is a LAN address. Part of stage's fixed overhead is transport, not model.

## Transcript agreement

Output is functionally equivalent — 12/20 transcripts byte-identical, mean character similarity **0.995**. The differences are minor orthographic/segmentation variants, not recognition failures:

| File | Stage | vLLM |
|---|---|---|
| `13549804631610655083` | …हावा सत्तरी किलोमिटर प्रति **घणटा**सम्म… | …हावा सत्तरी किलोमिटर प्रति **घण्टा**सम्म… |
| `13328006990214789340` | …जुन **बुथेफिस्ट र श्रलेगल** जस्ता लेखकहरूबाट… | …जुन **बुथे फिस्ट र स्लेगल** जस्ता लेखकहरूबाट… |

Stage applies an extra post-processing step (`processing_applied: ["nepali_model","devnagiri_syllabifying"]`) which accounts for some of the divergence.

## Caveats

- Latency benchmark only — **no WER/accuracy scoring** against FLEURS references.
- Concurrency 1. This says nothing about throughput under load, where vLLM's batching should widen the gap further.
- Single run of 20 files; no repeated trials for variance, and no cold-start isolation beyond one warm-up.

## Reproducing

Script: `<scratchpad>/bench_asr.sh` (`N=20 bash bench_asr.sh`); raw rows in `bench_raw.tsv`, per-file JSON in `resp/`. Adjust the `tail -n +150` offset to pick a different, still-uncached slice.
