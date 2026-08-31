# IndicConformer ASR on vLLM

AI4Bharat's IndicConformer 600M hybrid RNN-T/CTC model, serving all 22 Indic
languages through vLLM's OpenAI-compatible transcription API.

The model is non-autoregressive: one encoder pass plus a transducer decode
produces the whole transcript at prefill. It is `IsAttentionFree`, so vLLM
allocates **no KV cache** and disables chunked prefill automatically.

For how the integration works internally — conversion, the aggregate vocabulary,
the prefill-to-decode transcript carrier and the vLLM extension points it uses —
see [the design document](../../../docs/design/indic_conformer.md).

## 1. Convert the checkpoint

```bash
python examples/others/convert_indic_conformer.py \
    --nemo indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
    --out ./indic-conformer-600m
```

Writes `model.safetensors`, `config.json`, a decode-only `tokenizer.json`
covering all 22 languages, and `preprocessor_config.json`. Use `--decoder ctc`
to select the auxiliary CTC head instead of the primary RNN-T branch.

## 2. Serve

### Native

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve ./indic-conformer-600m \
    --served-model-name indicconformer \
    --port 8311 \
    --dtype bfloat16 \
    --max-model-len 1024 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.5 \
    --speculative-config '{"method": "transcript", "num_speculative_tokens": 128}'
```

`--speculative-config` is what makes this fast; see
[Latency](#latency) below. It is optional — drop it and the server behaves
identically, only ~24x slower per request.

`VLLM_USE_V2_MODEL_RUNNER=1` is required: the per-request transcript lives on a
`ModelState`, which only the V2 model runner constructs. The model raises a
clear error rather than misbehaving if it is unset.

### Docker

Build once, from the repository root (the build context must be the repo, not
this directory):

```bash
docker build -f examples/speech_to_text/indic_conformer/Dockerfile \
    -t indic-conformer:latest .
```

The image builds vLLM from this working copy, because `IndicConformerModelState`
depends on `vllm.v1.worker.gpu.model_states`, which released images predate.
It is a pure-Python change, so the build uses `VLLM_USE_PRECOMPILED=1` and
compiles no CUDA kernels.

Then run it, mounting the converted checkpoint read-only at `/model`:

```bash
docker run --rm --gpus all --ipc=host \
    -p 8311:8000 \
    -v "$PWD/indic-conformer-600m:/model:ro" \
    -v huggingface:/root/.cache/huggingface \
    indic-conformer:latest --gpu-memory-utilization 0.3
```

Arguments after the image name are appended to `vllm serve`, so anything vLLM
accepts works there.

Or with compose:

```bash
MODEL_DIR=$PWD/indic-conformer-600m docker compose \
    -f examples/speech_to_text/indic_conformer/docker-compose.yml up --build
```

`--ipc=host` (or `--shm-size`) matters: vLLM's engine uses shared memory, and
Docker's 64 MB default is too small.

## 3. Transcribe

```bash
curl -s -X POST \
  -F "file=@utterance.wav" \
  -F "model=indicconformer" \
  -F "language=ne" \
  -F "response_format=json" \
  http://localhost:8311/v1/audio/transcriptions
```

```json
{"text": "सेनाको आगमन हुनुअघि हाइटिलेसन अठार सयको दशकपछि यो रोगसँग सम्बन्धित समस्याहरूको सामना गर्नु परेको थिएन"}
```

## Languages

`language` selects the RNN-T output head, so it is not optional in the way it
is for a multilingual end-to-end model: passing the wrong code transcribes the
audio into the wrong script rather than degrading gracefully.

| | codes |
| --- | --- |
| ISO 639-1, in vLLM's language table | `as` `bn` `gu` `hi` `kn` `ml` `mr` `ne` `pa` `sa` `sd` `ta` `te` `ur` |
| Supported, absent from that table | `brx` `doi` `kok` `ks` `mai` `mni` `or` `sat` |

`ks` and `or` are valid ISO 639-1 codes that vLLM's Whisper-derived
`LANGUAGES` map simply does not carry; the rest have ISO 639-3 codes only.
Both groups are accepted. Any other code is rejected, because the checkpoint
has a head per language and nothing to fall back on.

## Latency

The transcript is decided in full during prefill, but vLLM samples one token
per engine step, so a 123-token transcript costs 123 sequential steps of pure
scheduler overhead. `--speculative-config '{"method": "transcript", ...}'`
removes that: the speculator reads the next `num_speculative_tokens` tokens
straight out of the model state's finished transcript, and because the model
forces those very ids at those very positions, verification accepts all of them.
Acceptance is 100% by construction, not by luck — `vllm:spec_decode_*` should
always show accepted equal to drafted.

Measured on one RTX 4090, 16.3 s Nepali clip, 30 warm serial requests:

| | off | `num_speculative_tokens: 128` |
| --- | --- | --- |
| e2e latency | 76.0 ms | **3.2 ms** |
| decode | 72.5 ms | 1.0 ms |
| prefill | 2.5 ms | 1.3 ms |
| 16 concurrent | 212 ms | 69 ms |

Transcripts are byte-identical either way. Raising the window past the longest
transcript you serve buys nothing; 128 covers a full 30 s chunk.

Prefill is small enough that the encoder and the RNN-T greedy loop are not
worth optimising — the 27 ms prefill figure you may see in
`vllm:request_prefill_time_seconds` over a server's lifetime is a cold-start
artifact, not the warm cost.

## Notes

- Audio is resampled to 16 kHz and split at low-energy points above 30 s.
- Prefix caching does nothing here: the model is attention-free and allocates no
  KV cache, so there is nothing to share. Leave it off.
- Speculative decoding other than `method: transcript` is rejected: the output
  is fully determined at prefill, so there is nothing to predict.
- Numerals are spelled out (`अठार सय`, not `1800`), which inflates WER against
  references that use digits.
