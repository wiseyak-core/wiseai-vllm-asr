# IndicConformer: a Non-Autoregressive ASR Model in vLLM

AI4Bharat's IndicConformer 600M is a hybrid RNN-T/CTC speech recognition model
covering 22 Indic languages. It is served through vLLM's OpenAI-compatible
`/v1/audio/transcriptions` endpoint, but it does not work the way every other
model in vLLM works: **there is no language model, no attention, no KV cache, and
nothing is sampled.** One encoder pass plus a transducer decode produces the
entire transcript during prefill, before a single token has been generated.

vLLM's generation loop nevertheless emits one token per scheduler step. This
document explains how the integration bridges those two facts, and which vLLM
extension points make it possible.

[TOC]

## 1. What the integration consists of

| File | Role |
| --- | --- |
| [`vllm/model_executor/models/indic_conformer.py`](../../vllm/model_executor/models/indic_conformer.py) | The model: processor, transcription interface, encode + carry + replay logic |
| [`vllm/model_executor/models/indic_conformer_rnnt.py`](../../vllm/model_executor/models/indic_conformer_rnnt.py) | Batched greedy RNN-T transducer and CTC decoding |
| [`vllm/transformers_utils/configs/indic_conformer.py`](../../vllm/transformers_utils/configs/indic_conformer.py) | `IndicConformerConfig` and the language ordering |
| [`vllm/v1/worker/gpu/model_states/indic_conformer.py`](../../vllm/v1/worker/gpu/model_states/indic_conformer.py) | Per-request transcript state on the V2 model runner |
| [`vllm/v1/worker/gpu/spec_decode/transcript.py`](../../vllm/v1/worker/gpu/spec_decode/transcript.py) | Replays the finished transcript many tokens per step (§8) |
| [`tests/models/multimodal/processing/test_indic_conformer.py`](../../tests/models/multimodal/processing/test_indic_conformer.py) | Frame arithmetic, id-carrier, vocabulary, language and draft-gather tests, plus the encoder length-group partition and the speculator signature contract |
| [`examples/others/convert_indic_conformer.py`](../../examples/others/convert_indic_conformer.py) | Offline `.nemo` → vLLM checkpoint converter |
| [`examples/speech_to_text/indic_conformer/`](../../examples/speech_to_text/indic_conformer/) | Serving instructions, Dockerfile, compose file |

Everything else is wiring into core. Three of those are one-line registry
entries:

- `"IndicConformerForTranscription": ("indic_conformer", …)` in
  [`registry.py`](../../vllm/model_executor/models/registry.py) `_MULTIMODAL_MODELS`
- `indic_conformer="IndicConformerConfig"` in
  [`config.py`](../../vllm/transformers_utils/config.py) `_CONFIG_REGISTRY`
- `"IndicConformerConfig"` in
  [`configs/__init__.py`](../../vllm/transformers_utils/configs/__init__.py) `_CLASS_TO_MODULE`

The `"transcript"` speculative method is the only genuinely new concept added to
core, and costs rather more:

- [`config/speculative.py`](../../vllm/config/speculative.py) — `"transcript"` in
  the `SpeculativeMethod` literal, plus a `_verify_args` branch that zeroes the
  prompt-lookup window and points `draft_model_config` at the target model,
  since there is no draft model to load.
- [`config/vllm.py`](../../vllm/config/vllm.py) — method listed alongside the
  other draft-model-free methods.
- [`spec_decode/__init__.py`](../../vllm/v1/worker/gpu/spec_decode/__init__.py) —
  `init_speculator` dispatch.
- [`spec_decode/speculator.py`](../../vllm/v1/worker/gpu/spec_decode/speculator.py)
  — a new no-op `BaseSpeculator.bind_runner_state`, inherited unchanged by every
  other speculator.
- [`gpu/model_runner.py`](../../vllm/v1/worker/gpu/model_runner.py) — one call to
  `self.speculator.bind_runner_state(self.model_state, self.req_states)`.

### 1.1 Core mechanisms consumed

| Core mechanism | API | Use here |
| --- | --- | --- |
| `SupportsTranscription` | `models/interfaces.py` | `supports_transcription_only`, `validate_language`, `get_generation_prompt`, `get_speech_to_text_config`, `get_num_audio_tokens`, `post_process_output` |
| `SupportsMultiModal` | same | `embed_multimodal` returns the carrier *as* the audio embedding |
| `IsAttentionFree` | same | no KV blocks; chunked prefill disabled, which is what lets `_capture_transcripts` assume a prefilling row holds its whole prompt |
| Multimodal processing | `MULTIMODAL_REGISTRY.register_processor`, `BaseMultiModalProcessor`, `PromptReplacement`, `MultiModalFieldConfig.batched(..., keep_on_cpu=True)`, `MultiModalDataParser(target_sr=16000)` | one placeholder token → `num_frames` copies of id 0 |
| Embedding merge | `models/utils._merge_multimodal_embeddings` | asserts placeholder count; a one-frame `num_audio_frames` error is a hard crash, not a silent misalignment |
| `ModelState` | `model_states/__init__.py` dispatch on `get_model_state_cls`; extends `DefaultModelState` | `prepare_inputs_embeds`, `prepare_inputs`, `prepare_dummy_inputs`, `remove_request`, `output_tokens`; persistent `_forced_buffer` for FULL cudagraph address stability |
| Speculative decoding | `SpeculativeMethod`, `init_speculator`, `BaseSpeculator.bind_runner_state` | `TranscriptSpeculator.propose` gathers from the model state; `draft_logits = None` forces greedy verification |
| Sampler / logits | ordinary `compute_logits` → sampler | ±1e4 one-hot; sampling params cannot perturb a decided transcript |

Two couplings are duck-typed and fail only at server start:
`TranscriptSpeculator.propose` must match `BaseSpeculator.propose`
name-for-name (a core `num_tokens_across_dp` → `dp_sync` rename once shipped as
a warmup `TypeError`; now pinned by `TestTranscriptSpeculatorContract`), and
`IndicConformerModelState` imports the private `_ID_HIGH` / `_ID_LOW` /
`_ID_RADIX` constants from the model module.

## 2. Step 0 — offline checkpoint conversion

The upstream checkpoint is a NeMo `EncDecHybridRNNTCTCBPEModel` `.nemo` archive.
It cannot be loaded by NeMo itself: it declares `tokenizer.type: multilingual` and
`joint.multisoftmax: true`, both AI4Bharat fork features. The converter therefore
never imports NeMo — a `.nemo` file is just a tar holding `model_config.yaml` and
a plain `model_weights.ckpt`.

```bash
python examples/others/convert_indic_conformer.py \
    --nemo indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
    --out ./indic-conformer-600m
```

Four outputs:

**`model.safetensors`** — NeMo's `ConformerEncoder` and HF's `ParakeetEncoder` are
the same architecture under different parameter names, so the encoder conversion is
a pure rename (`ENCODER_RENAMES`): no reshapes, transposes or dtype casts. The RNN-T
prediction network and joint projections are renamed likewise (`RNNT_RENAMES`). The
22 per-language output heads live at `joint.joint_net.<i>.<language>.<param>` in
NeMo and are mapped by `_map_joint_head` to `rnnt.joint.heads.<index>.<param>`,
where `index` is the language's position in `joint.language_keys`. `preprocessor.*`
and `spec_augment.*` are dropped — vLLM recomputes the mel filterbank analytically,
and SpecAugment is training-only.

**`config.json`** — `build_config` reads `block_size` as
`len(aux_ctc_vocabulary) // len(languages)` and translates NeMo's encoder keys into
a `parakeet_encoder` sub-config.

**`tokenizer.json`** — a decode-only `WordLevel` tokenizer over the full aggregate
vocabulary. Pieces repeat across language blocks (1819 of 5632 ids for this
checkpoint), which a `vocab` dict cannot express, so duplicates are suffixed with
Unicode Private Use Area characters (`PUA_BASE = 0xE000`) and the decoder strips
them again. Because vLLM never needs to *encode* text for this model, a
one-directional id→piece map is sufficient, and a single tokenizer serves all 22
languages.

**`preprocessor_config.json`** — a `ParakeetFeatureExtractor` config verified
against the filterbank and window stored in the checkpoint (slaney norm + slaney
mel scale, symmetric Hann window). Dither is deliberately omitted: it would make
features non-deterministic and thus make vLLM's multimodal processor cache unsound.

## 3. The vocabulary model

`IndicConformerConfig` describes an *aggregate* multilingual vocabulary:

```text
block 0 (as)   block 1 (bn)   …   block 21 (ur)   blank   EOS
[0 … 255]      [256 … 511]        [5376 … 5631]   5632    5633
└── 22 blocks × block_size = 256 ──┘
vocab_size = 5634
```

- The order of `INDIC_CONFORMER_LANGUAGES` is **load-bearing**: a language's
  position is both its block index into this vocabulary and its index into the
  RNN-T joint's stacked per-language heads.
- `blank_token_id = 5632` is shared by all languages and doubles as the RNN-T
  `blank_as_pad` embedding row.
- `eos_token_id = 5633` does not exist in the checkpoint. It is synthetic, emitted
  only to tell vLLM that a transcript is finished.
- `hidden_size = 8` is **not** a model dimension. It documents the width of the
  carrier tensor described in §4.4; the encoder's real width is
  `encoder_config["hidden_size"]`. Note that the model does not read this field:
  the width in force is the module constant `CARRIER_WIDTH = 8` in
  `indic_conformer.py`. The two can drift silently. The *encoding* is shared —
  `IndicConformerModelState` imports `_ID_HIGH`, `_ID_LOW` and `_ID_RADIX` from
  the model module — but the width is not.

Two local↔global id spaces coexist and must be converted explicitly:

| | width | blank |
| --- | --- | --- |
| RNN-T joint head (per language, *local*) | `block_size + 1` = 257 | local id 256 |
| Auxiliary CTC head (single, *global*) | `22 × 256 + 1` = 5633 | global id 5632 |

Getting this wrong produces fluent-looking but wrong text rather than an error.

## 4. Request flow, end to end

```mermaid
flowchart TD
    A["POST /v1/audio/transcriptions<br/>file + language"] --> B["SupportsTranscription<br/>validate_language / get_generation_prompt"]
    B --> C["prompt = [AUDIO_TOKEN_ID]<br/>+ audio + language kwarg"]
    C --> D["IndicConformerProcessor<br/>mel features, num_frames, language_index"]
    D --> E["_get_prompt_updates<br/>1 placeholder → num_frames placeholders"]
    E --> F["embed_multimodal (PREFILL)<br/>encoder + RNN-T/CTC greedy decode"]
    F --> G["transcript encoded as mm embeddings<br/>2 base-128 digits per slot"]
    G --> H["ModelState.prepare_inputs_embeds<br/>_capture_transcripts → transcripts[slot]"]
    H --> I["ModelState.prepare_inputs (EACH STEP)<br/>gather forced_token_ids"]
    I --> J["forward → compute_logits<br/>±1e4 one-hot"]
    J --> K["sampler emits the id<br/>detokenizer streams text"]
    K --> |"next step"| I
    K --> |"EOS"| L["post_process_output → response"]
```

### 4.1 Entering through the transcription API

`IndicConformerForTranscription` implements `SupportsTranscription` with
`supports_transcription_only = True`.

- **`validate_language`** is stricter than the base implementation, which accepts
  any code Whisper knows with a warning. This checkpoint has one output head per
  language and nothing to fall back on, so an unknown code raises. Two groups are
  accepted: the 14 codes present in vLLM's Whisper-derived `LANGUAGES` table
  (`supported_languages`), and 8 more the checkpoint serves that the table simply
  does not carry (`extra_languages`: `brx doi kok ks mai mni or sat`).
- **`get_speech_to_text_config`** declares 16 kHz, a 30 s maximum clip with 1 s
  overlap, and an energy-based split window — longer audio is chunked by the
  serving layer.
- **`get_generation_prompt`** builds the whole prompt: a single `AUDIO_TOKEN_ID`
  token, the raw audio, and `mm_processor_kwargs={"language": …}` (defaulting to
  `hi`). The token id is arbitrary — it is never embedded, only counted.
- **`get_num_audio_tokens`** lets the scheduler budget the request before any
  audio is processed.

### 4.2 Feature extraction and the frame count

This checkpoint ships no HF `Processor`, so `IndicConformerProcessor` stands in for
one: it wraps `ParakeetFeatureExtractor` and returns three fields —
`input_features` (mel), `num_frames`, and `language_index`. The last two are marked
`keep_on_cpu=True` in `_get_mm_fields_config`.

`num_frames` is computed by `num_audio_frames`, which mirrors
`ParakeetPreTrainedModel._get_subsampling_output_length`. **This count must equal
the encoder's real output length exactly** — a one-frame disagreement is a hard
assert deep inside `_merge_multimodal_embeddings`. Two subtleties are called out in
the code:

- `add_pad = (kernel_size - 1) // 2 * 2 - kernel_size` is `-1` for the default
  kernel size of 3, not `-2`. Using `-2` agrees with the encoder only when every
  intermediate length is even, and silently drops the final frame otherwise.
- The placeholder count is taken from `input_features.shape[-2]`, not from the
  attention mask: the extractor marks one fewer row valid than it returns, and the
  encoder consumes every returned row.

### 4.3 Prompt expansion

`_get_prompt_updates` replaces the single `AUDIO_TOKEN_ID` with `num_frames` copies
of it. After this, **the prompt length equals the encoder frame count**, which is
what gives the transcript somewhere to live: one prompt position per potential
output token.

### 4.4 Prefill: transcribe, then smuggle the answer forward

`embed_multimodal` does the entire job of the model:

1. `_encode` runs `ParakeetEncoder` over the ragged
   `[mel_frames, num_mel_bins]` items. It does not pad to a single batch width:
   `_length_groups` sorts by length and scores equal-size bucketings by padded
   work (`Σ group_size × group's longest`), taking the best only if it beats the
   single-batch baseline by `_MIN_SAVING = 0.15` and never producing a group
   below `_MIN_GROUP = 8` (a short tail is folded into its neighbour).
   `_encode_group` pads and masks each bucket; results are scattered back into
   arrival order at the full padded width, so callers cannot distinguish it from
   a single padded batch. `_encode` returns hidden states only — masks are
   internal to each group. Motivation: FLEURS-like traffic runs 3.2–27.9 s, and
   padding a width-32 batch to its longest wastes about half the encoder.
2. Depending on `decoder_branch`, either `RNNTGreedyDecoder.decode` (default) or
   `ctc_greedy_decode` turns encoder output into global token ids (§5).
3. `_encode_transcript` lays each hypothesis out over that request's `num_frames`
   placeholder slots, padding with EOS. If a transcript is longer than the slot
   count it is truncated with a warning.

The result is returned **as the multimodal embeddings**: a
`[frames, CARRIER_WIDTH=8]` float tensor whose first two channels hold the token
id for that output position.

Why two channels? A bf16 mantissa is 8 bits, so an id up to 5633 is not exactly
representable as a single float. Splitting into two base-128 digits
(`_ID_RADIX = 128`) keeps both halves under 128 and therefore exact in bf16, fp16
and fp32 alike. The remaining 6 channels are padding for a friendlier shape.

Returning the transcript through the multimodal embeddings is what makes it survive
prefill for free: vLLM's **encoder cache** keys these tensors by `mm_hash`, so a
repeated audio item does not get re-transcribed.

`embed_input_ids` returns zeros for every text position and merges the multimodal
embeddings in via `_merge_multimodal_embeddings` — text tokens carry nothing,
because every emitted id comes from the transcript.

### 4.5 Holding the transcript: `IndicConformerModelState`

`get_model_state_cls()` returns `IndicConformerModelState`, a subclass of
`DefaultModelState` on the V2 GPU model runner. It owns two device buffers:

- `transcripts[max_num_reqs, max_model_len]` — the decoded ids per request slot
- `prompt_lens[max_num_reqs]` — the prompt length per slot

**On prefill**, `prepare_inputs_embeds` calls `_capture_transcripts`, which decodes
the two carrier channels back into int32 ids and copies each prefilling row's
transcript into its slot. This is safe precisely because the model is
`IsAttentionFree`: chunked prefill is disabled automatically, so a prefilling row
always holds its whole prompt.

**On every step**, `prepare_inputs` computes, for each scheduled token position:

```python
index = positions - prompt_lens[slots] + 1
forced = transcripts[slots, index]
```

The token sampled after consuming the token at `position` is the one at
`position - prompt_len + 1` in the transcript — the final prompt position yields
transcript token 0. The result goes into `_forced_buffer`, a *persistent*
allocation: FULL CUDA graph capture and replay must see the same address, which is
also why `prepare_dummy_inputs` hands back a slice of that same tensor rather than
a fresh one. Padding rows are filled with EOS.

### 4.6 Forward and logits

`forward` receives `forced_token_ids` as a keyword argument and simply re-encodes
each id into the 8-wide carrier. It is deliberately branch-free and static-shaped
so it is CUDA-graph capturable; when `forced_token_ids` is absent (dummy/warmup
runs) it returns zeros.

`compute_logits` reads the two channels back into an id and scatters a one-hot with
a `±1e4` margin. The margin is large enough that the argmax survives division by any
temperature the API accepts, so sampling parameters cannot corrupt a transcript that
is already decided. Once the slots run out, EOS is emitted and the request finishes.

`post_process_output` is `text.strip()`, which removes the leading space produced
by the vocabulary's word-initial marker along with any trailing whitespace.

## 5. Decoding internals

### 5.1 RNN-T greedy transducer

`RNNTGreedyDecoder.decode` follows NeMo's `greedy_batch`: every lane keeps its own
frame pointer and per-frame symbol counter, so a batch of different-length
utterances decodes in one pass. Per step it scores the current frame against the
current prediction state, and:

- a non-blank emission (subject to `max_symbols`) writes a token, advances the
  prediction network, and **holds** the frame pointer;
- a blank (or hitting the symbol cap) advances the frame pointer and resets the
  counter.

Three details that silently corrupt output if changed:

- **`blank_as_pad`** — the prediction network's step-0 input is the embedding row of
  the *global* blank, not zeros. Hence the embedding is `vocab_size + 1` rows wide.
- **The prediction network is fed the language-local id.** Feeding the global id
  instead yields fluent but stuttering output. Local ids are converted to global
  only at the end, by adding `language_index * block_size`.
- **Termination is checked every `sync_interval` (8) steps**, not every step: each
  check is a device sync, so the cost is amortised.

Two further details of the loop that read as bugs and are not:

- **The token write is unconditional** (`tokens[lane, slot] = best`). The
  `written` counter is what commits a slot, so a non-emitting lane only dirties
  a slot it has not claimed, and either overwrites it on a later emit or leaves
  it past its own count where it is never read. A `torch.where` would add a
  select per step and buy nothing.
- **`RNNTJoint.gather_head` materialises each lane's output head once**, before
  the loop. A lane's language is fixed for the utterance, so the gather is
  loop-invariant; inside the step it copies `[batch, num_local, joint]` of
  weights per iteration — about 5 MB per step at batch 8 — on a loop that is
  already host-bound. `RNNTJoint.forward` therefore takes the gathered
  `(weight, bias)` pair as an argument.

`RNNTJoint` stores the 22 output heads *stacked* as `head_weight` /`head_bias`
parameters rather than as a `ModuleList`, so a batch may mix languages: each lane
indexes its own head and the projection is one batched `baddbmm`. `load_weights`
handles this by fanning `rnnt.joint.heads.<i>.<param>` into row `i` of the stacked
parameter.

Encoder frames are projected once (`joint.encoder_proj`) rather than once per
emitted symbol.

### 5.2 CTC greedy

`ctc_greedy_decode` restricts the argmax to the request's own language block plus
the shared blank, then collapses repeats via `torch.unique_consecutive` and drops
blanks. This is **deliberately a different rule from NeMo's**, which argmaxes over
the whole aggregate vocabulary: without the restriction the model happily emits
Hindi pieces for Nepali audio.

### 5.3 Precision

`load_weights` ends with `self.rnnt.float()`. A near-tie in the transducer argmax
changes the text, so the RNN-T branch stays in fp32 even when the encoder runs in
bf16. `load_weights` also validates coverage: unexpected checkpoint tensors and
missing parameters both raise, with non-persistent buffers (e.g. the encoder's
analytically derived positional `inv_freq`) excluded from the required set.

## 6. Which vLLM machinery this relies on

| vLLM extension point | What it provides here |
| --- | --- |
| `_CONFIG_REGISTRY` / `_CLASS_TO_MODULE` | Loads `IndicConformerConfig` for a `model_type` transformers does not know |
| `SupportsTranscription` | `/v1/audio/transcriptions` handling: language validation, audio chunking, prompt construction, output post-processing |
| `SupportsMultiModal` + `MULTIMODAL_REGISTRY.register_processor` | Audio parsing/resampling (`MultiModalDataParser(target_sr=16000)`), placeholder expansion, processor caching |
| Encoder cache | Keys the transcript-bearing embeddings by `mm_hash`; identical audio is transcribed once |
| `IsAttentionFree` | No KV blocks are allocated at all, and chunked prefill is disabled — which is what lets `_capture_transcripts` assume a whole prompt per prefilling row |
| `get_model_state_cls` / `DefaultModelState` (V2 runner) | Per-request buffers that live across scheduler steps, and the `forward` kwargs hook used for `forced_token_ids` |
| CUDA graphs | Supported, because `forward` is branch-free, static-shaped, and reads a persistent buffer |
| `BaseDummyInputsBuilder` | 30 s of dummy audio for profiling and warmup runs |

Two configurations are rejected at construction time with explicit errors rather
than misbehaving:

- **V1 model runner** — the transcript lives on a `ModelState`, which only the V2
  runner constructs. `VLLM_USE_V2_MODEL_RUNNER=1` is required.
- **Speculative decoding**, except `method: transcript` — there is nothing to
  predict when the output is fully determined at prefill. `transcript` is the
  inverse of a drafter: it replays the already-decided answer several tokens per
  step, which is how the integration avoids paying one scheduler step per token
  (see §8).

`supports_prompt_embeds = False` on the model state, because the multimodal
embeddings are already spoken for.

## 7. Serving

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve ./indic-conformer-600m \
    --served-model-name indicconformer \
    --port 8311 --dtype bfloat16 \
    --max-model-len 1024 --max-num-seqs 32 \
    --gpu-memory-utilization 0.5 \
    --speculative-config '{"method": "transcript", "num_speculative_tokens": 128}'
```

```bash
curl -s -X POST \
  -F "file=@utterance.wav" -F "model=indicconformer" \
  -F "language=ne" -F "response_format=json" \
  http://localhost:8311/v1/audio/transcriptions
```

Operational notes:

- **`language` is not optional** the way it is for an end-to-end multilingual
  model. It selects the RNN-T output head; the wrong code transcribes into the
  wrong script rather than degrading gracefully.
- **`max_model_len` bounds the transcript**, since a transcript is at most one
  token per audio placeholder and the placeholders are the prompt.
- **Prefix caching is pointless**: there is no KV cache to share. It is safe to
  enable and buys nothing.
- **`--speculative-config method=transcript`** is what keeps latency low; see §8.
- Numerals are spelled out (`अठार सय`, not `1800`), which inflates WER against
  digit-using references.

See [`examples/speech_to_text/indic_conformer/README.md`](../../examples/speech_to_text/indic_conformer/README.md)
for conversion, Docker and compose instructions.

## 8. Latency: replaying the transcript instead of re-deriving it

Everything above makes the transcript correct; this section is what makes it
fast. The carrier hands `forward` one forced id per step, so a 123-token
transcript costs 123 sequential scheduler steps — roughly 0.6 ms each of pure
engine overhead, for an answer that was complete before the first step ran.
Decode, not the encoder, is where the time goes.

`TranscriptSpeculator`
([`vllm/v1/worker/gpu/spec_decode/transcript.py`](../../vllm/v1/worker/gpu/spec_decode/transcript.py))
removes it. Each step it reads the next `num_speculative_tokens` ids straight
out of `IndicConformerModelState.transcripts` via `output_tokens()` — the same
positional gather `prepare_inputs` performs for `forced_token_ids`, widened
along the position axis. The engine then verifies those tokens in one batched
step.

The crucial property is that this is **not** speculation. The target's
`compute_logits` emits a one-hot at the forced id for each position, and the
forced id at position *p* is by definition the drafted id at position *p*.
Greedy rejection sampling therefore accepts every token — always, not usually.
`vllm:spec_decode_num_accepted_tokens_total` equal to
`vllm:spec_decode_num_draft_tokens_total` is an invariant here; a shortfall
means `output_tokens` and `prepare_inputs` have drifted out of step on the
prompt-length offset, and is a bug rather than a tuning problem.

Measured on one RTX 4090, 16.3 s Nepali clip, 30 warm serial requests. These
figures predate the prefill work in §8.1, so treat the absolute numbers as an
upper bound and the ratio as the point:

| | off | `num_speculative_tokens: 128` |
| --- | --- | --- |
| e2e latency | 76.0 ms | 3.2 ms |
| decode | 72.5 ms | 1.0 ms |
| prefill | 2.5 ms | 1.3 ms |
| 16 concurrent | 212 ms | 69 ms |

At batch 1 warm prefill is ~1–2 ms, which is why the speculator was the first
thing optimised. (`request_prefill_time` averaged over a server's whole lifetime
reads far higher — that is cold-start JIT, not steady-state cost.)

### 8.1 Prefill: what changed since those numbers

Single-request prefill is cheap, but it does not stay cheap under batching, and
the greedy loop's cost scales with audio length rather than batch size. Three
changes since, none of which alter a single output token:

- **`RNNTJoint.gather_head` hoists the per-lane head out of the decode loop.**
  `self.head_weight[language_index]` is an advanced index, so it allocates and
  copies rather than viewing — roughly `8 × 257 × 640 × 4 B ≈ 5 MB` per step at
  batch 8, plus a transpose and two kernel launches, all recomputing identical
  bytes because a lane's language is fixed for the utterance. The loop is
  host-bound, so removing launches matters more than removing FLOPs.
- **The emission write dropped its read-modify-write.**
  `tokens[lane, slot] = torch.where(emit, best, tokens[lane, slot])` became
  `tokens[lane, slot] = best`: three kernels to one, protecting slots that the
  `written` counter already guarantees are never read back (§5.1).
- **`_length_groups` stopped padding every batch to its longest clip** (§4.4).
  Encoder cost is proportional to padded width, so one 27.9 s clip used to
  charge every co-batched request for 27.9 s of audio. For 32 requests spread
  evenly over 3.2–27.9 s, one padded batch costs `32 × 27.9 = 892` length-units
  against `8 × (8.8 + 15.2 + 21.5 + 27.9) ≈ 587` for four groups of 8 — about a
  third of the encoder's work. The split is guarded by `_MIN_GROUP` and
  `_MIN_SAVING` so uniform batches still run in a single call.

The three are complementary: the first two make each decode step cheaper, the
third makes each batch cheaper, and the speculator above reduces the number of
steps.

Not a speedup, despite landing alongside them: `TranscriptSpeculator.propose`'s
`num_tokens_across_dp` parameter became `dp_sync: DPSyncState`, tracking a core
signature change (§1.1).

## 9. Tests

```bash
.venv/bin/python -m pytest tests/models/multimodal/processing/test_indic_conformer.py -v
```

Five groups, each guarding a failure mode that would otherwise surface as wrong
text rather than an exception:

1. **Frame arithmetic** — `num_audio_frames` against reference values, odd lengths
   not truncated, monotonicity, batched == scalar.
2. **Id carrier** — every id round-trips in fp32/fp16/bf16, and a single-channel
   encoding demonstrably would not.
3. **Vocabulary layout** — 22 languages in order, blocks tile the vocabulary,
   blank/EOS/`vocab_size` sit where §3 says.
4. **Language validation** — both accepted groups pass, unknown codes raise, and
   the declared languages cover the checkpoint.
5. **Draft gather** — `output_tokens` agrees with the id `prepare_inputs` forces
   at the same position, across slots with different prompt lengths. A drift
   here costs latency silently: drafts are rejected, never wrong.
