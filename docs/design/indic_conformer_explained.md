# IndicConformer, Explained

A guided tour of how speech becomes text in vLLM, for readers who have not met
RNN-T, CTC or Conformer before.

This is the tutorial companion to
[IndicConformer: a Non-Autoregressive ASR Model in vLLM](indic_conformer.md).
That document is the specification — precise, complete, and written for someone
reviewing the code. This one builds the intuition first: the theory from zero,
diagrams of the architecture, and a single three-second Hindi clip traced all the
way through with real numbers.

[TOC]

## 1. The whole thing in one paragraph

You POST a `.wav` file. A Conformer **encoder** turns the audio into a short
sequence of frame vectors. A **transducer** walks those frames and emits token
ids. That is the entire model, and it finishes during vLLM's *prefill* step —
before a single token has been "generated".

But vLLM's engine is built to sample one token per step from a language model.
There is no language model here, no attention, no KV cache, and nothing is
sampled. So the integration does something unusual: it hides the finished
transcript inside the multimodal embeddings, and every subsequent engine step
just reads the next id back out and forces it. The generation loop becomes a
playback head.

```mermaid
flowchart LR
    A["🎙️ audio<br/>48000 samples"] --> B["mel<br/>[301, 80]"]
    B --> C["Conformer encoder<br/>[38, d_model]"]
    C --> D["RNN-T greedy decode<br/>9 token ids"]
    D --> E["hide ids in the<br/>multimodal embeddings"]
    E --> F["engine step 1..9<br/>replay one id each"]
    F --> G["📝 text"]

    subgraph one["one prefill pass — the real work"]
        B
        C
        D
        E
    end
    subgraph many["N engine steps — pure bookkeeping"]
        F
    end
```

---

## 2. The theory, from zero

### 2.1 Why speech recognition is hard to set up

Three seconds of audio at 16 kHz is 48000 numbers. The transcript might be nine
tokens. So the input is thousands of times longer than the output — and nobody
labelled *which* slice of audio corresponds to which token. A training set gives
you the audio and the sentence, and nothing in between.

This is the **alignment problem**. Everything below is a different answer to it.

### 2.2 CTC: guess at every frame, then collapse

The simplest answer. At every single encoder frame, predict either a token or a
special symbol called **blank** (`∅`, meaning "nothing to say here"). Then
post-process the frame-by-frame guesses with two rules:

1. collapse runs of the same symbol into one;
2. delete the blanks.

```
frames :  ∅  ∅  न  न  न  ∅  म  म  ∅  स  स  ∅  ते  ∅
collapse:  ∅     न     ∅  म     ∅  स     ∅  ते  ∅     (unique_consecutive)
drop ∅  :        न        म        स        ते
result  :  न म स ते
```

Note that the blank is what lets you write a doubled letter: `म ∅ म` collapses to
`म म`, while `म म` collapses to a single `म`.

CTC is fast — one argmax per frame, fully parallel — but each frame's decision is
made *independently* of the others. The model has no memory of what it has
already emitted, so it cannot learn that certain token sequences are implausible.

In this codebase CTC is [`ctc_greedy_decode`](../../vllm/model_executor/models/indic_conformer_rnnt.py),
the auxiliary branch. Its two lines of collapse are literally rules 1 and 2:

```python
best = block.argmax(dim=-1)
collapsed = torch.unique_consecutive(best)
emitted = collapsed[collapsed != block_size]   # block_size is the blank
hypotheses.append(emitted + start)             # local ids → global ids
```

That last line matters: `block` is only the request's own language slice, so
`argmax` returns a **language-local** id. The `+ start` is what makes the
function's return value global, the same offset the RNN-T branch applies in §3.

### 2.3 RNN-T: add a memory, and a rule about who moves

The transducer (RNN-T, from Graves 2012) fixes CTC's blind spot by adding a small
autoregressive network over the tokens emitted so far. Three parts:

| Part | What it sees | What it is |
| --- | --- | --- |
| **Encoder** | the audio | Conformer; produces one vector per frame |
| **Prediction network** | tokens emitted so far | an embedding + LSTM — a tiny language model |
| **Joint network** | one encoder frame + the prediction state | a small MLP producing scores over `vocab + blank` |

Decoding is a walk over a grid of *(audio frame × tokens emitted)*, governed by
one rule:

- **argmax is blank** → nothing more to say about this frame → **move right** to
  the next frame. The prediction network does *not* update.
- **argmax is a real token** → **emit it, move up**, and feed it to the
  prediction network. The frame pointer *stays put*, so a single frame can emit
  several tokens.

```
tokens
emitted
  ^
 3|                              ● ─ ─ ─ ─ ─ ─ ─ ─ ─ ─→ (blank, blank, ...)
  |                              │ emit
 2|                    ● ─ ─ ─ ─ ┘
  |                    │ emit
 1|          ● ─ ─ ─ ─ ┘
  |          │ emit
 0| ● ─ ─ ─ ─┘
  +──┬────┬────┬────┬────┬────┬────┬──→  audio frames
     f0   f1   f2   f3   f4   f5   f6

  ─ ─→  blank : advance the frame, prediction network frozen
    │   token : emit, hold the frame, prediction network steps
```

The path is a staircase, always monotonic — which is exactly why transducers
stream well: you never need to look backwards.

Two safety valves in [`RNNTGreedyDecoder.decode`](../../vllm/model_executor/models/indic_conformer_rnnt.py):
`max_symbols` caps how many tokens one frame may emit (otherwise a confident
model can loop forever on one frame), and the loop runs at most
`num_frames * (1 + max_symbols)` steps.

The batched implementation gives every utterance in the batch its *own* frame
pointer and symbol counter, so a batch of different-length clips decodes in one
pass. Checking "has everyone finished?" costs a GPU→CPU sync, so it is only done
every `sync_interval = 8` steps rather than every step.

Two details of that loop are easy to misread:

- **The emission write is unconditional.** The loop does `tokens[lane, slot] =
  best` for every lane, emitting or not. What actually commits a slot is the
  `written` counter, which only advances on an emit — so a blanking lane just
  dirties a slot it has not claimed yet, and either overwrites it on a later
  emit or leaves it beyond its own count, where it is never read back.
- **The output head is gathered once, not per step.** `RNNTJoint.gather_head`
  materialises each lane's `[num_local_tokens, joint_hidden]` weight slice
  before the loop starts, and `forward` takes it as an argument. A lane's
  language cannot change mid-utterance, so the gather is loop-invariant.

Both are recent changes, and both are about speed rather than correctness —
this loop is host-bound, so kernel launches are the currency. §7 works through
what they cost before and why it mattered.

### 2.4 Conformer: the encoder

The encoder first **subsamples**. Mel frames arrive at 100 per second, which is
far more resolution than a token needs. A stack of strided convolutions reduces
that by `subsampling_factor = 8`, to roughly 12.5 frames per second — an 8×
saving on everything downstream.

Then a stack of Conformer blocks, each a sandwich:

```
        ┌──────────────────────────────────────────────┐
 in ───►│ ½·FFN → MHSA(rel. pos) → Conv → ½·FFN → LN   │───► out
        └──────────────────────────────────────────────┘
             ▲          ▲            ▲
        macaron    global context   local context
         halves    (self-attention)  (depthwise conv)
```

Self-attention captures long-range context; the convolution module captures the
local, phoneme-scale detail that attention is bad at. The two "half" feed-forward
layers wrapping them is the *macaron* structure from the Conformer paper.

vLLM does not re-implement any of this. NeMo's `ConformerEncoder` and
Hugging Face's `ParakeetEncoder` are the same architecture with different
parameter names, so the checkpoint conversion is a **pure rename** — no reshapes,
no transposes, no dtype casts (`ENCODER_RENAMES` in
[`convert_indic_conformer.py`](../../examples/others/convert_indic_conformer.py)).

### 2.5 Hybrid: one encoder, two heads

This checkpoint is a NeMo `EncDecHybridRNNTCTCBPEModel`. One encoder feeds both a
CTC head and an RNN-T decoder, trained jointly. `decoder_branch` in the config
picks which one serves; `rnnt` is the primary and the default, `ctc` is the
faster auxiliary.

```mermaid
flowchart TD
    E["Conformer encoder"] --> C["CTC head<br/>Conv1d → 5633 logits/frame"]
    E --> J["RNN-T joint"]
    P["prediction network<br/>Embedding + LSTM"] --> J
    J --> O["257 logits<br/>for this language"]
    C --> CO["argmax → collapse"]
    O --> RO["argmax → emit / advance"]
```

---

## 3. The multilingual vocabulary — the part that bites

Everything above is standard. This is where IndicConformer is unusual, and where
the two source files carry their sharpest warnings.

The checkpoint covers **22 languages** with **one shared model**. It does this by
concatenating 22 separate SentencePiece vocabularies of 256 tokens each into one
flat id space, plus a single shared blank at the end:

```
global id:   0 ...  255 | 256 ...  511 | 512 ...  767 | ... | 5376 ... 5631 | 5632  | 5633
             └─ as (0) ─┘ └─ bn (1) ──┘ └─ brx (2) ──┘       └─ ur (21) ───┘  <blk>   </s>
                                                                              shared   added
                                                                              blank   by vLLM

block_size = 256      22 * 256 = 5632 real tokens      vocab_size = 5634
```

The `</s>` at 5633 does not exist in the checkpoint at all. vLLM adds it purely
as a way to say "the transcript is over" — see §5.

### The two id spaces

Here is the trap. The **CTC head** is one wide output over that whole flat space:
5633 logits per frame, one shared blank. But the **RNN-T joint** has *one head
per language*, each only `256 + 1 = 257` wide, with its **own local blank**:

```
RNN-T head for language L:   [ 0 ... 255 | 256 ]
                               tokens      local blank
convert to global:             + L * 256
```

So a Hindi RNN-T head emitting local id `12` means global id
`6 * 256 + 12 = 1548`. Local and global are different number systems, and the
code must convert explicitly — which it does exactly once, at the very end of
decoding:

```python
offsets = language_index * self.block_size
tokens = tokens + offsets.unsqueeze(1)
```

### Three rules, and what happens when you break them

The module docstring in
[`indic_conformer_rnnt.py`](../../vllm/model_executor/models/indic_conformer_rnnt.py)
opens with a warning that deserves repeating: get any of these wrong and you get
**fluent-looking but wrong text, not an error**. Nothing crashes. That is the
whole danger.

| Rule | Where | Break it and you get |
| --- | --- | --- |
| Local ids become global by `+ language_index * 256`, once, at the end | `decode`, the `offsets` lines | every token decoded from the wrong language's block — plausible text in the wrong script |
| `blank_as_pad`: the prediction network's step-0 input is the **global** blank's embedding row (5632), not zeros | `previous = torch.full(..., self.global_blank_id)` | a subtly wrong first token, cascading through the LSTM |
| The prediction network is fed the **language-local** id, not the global one | `self.prediction(best, state)` — `best` is local | fluent but **stuttering** output: repeated words and phrases |

That third one is the sneakiest. It looks harmless — you have the global id right
there, why not use it? — and it produces text that reads fine at a glance.

### And one deliberate divergence from NeMo

`ctc_greedy_decode` does **not** argmax over the whole 5633-wide output the way
NeMo does. It first slices out the request's own language block and the shared
blank, and argmaxes only over those 257 columns:

```
full CTC logits for one frame  (5633 wide)
┌──────┬──────┬─── ... ───┬────────┬─── ... ───┬──────┬───────┐
│  as  │  bn  │           │   hi   │           │  ur  │ <blk> │
└──────┴──────┴─── ... ───┴────────┴─── ... ───┴──────┴───────┘
                          └───┬────┘                  └───┬───┘
                              │  torch.cat              │
                              ▼                          ▼
                        ┌────────────┬───────┐
   what argmax sees  →  │  256 cols  │ blank │   (257 wide)
                        └────────────┴───────┘
```

```python
block = torch.cat(
    [frames[:, start : start + block_size], frames[:, blank_id : blank_id + 1]],
    dim=-1,
)
```

Without that restriction the model "will happily emit Hindi pieces for Nepali
audio" — the blocks are not disjoint in score space, and Hindi is the
highest-resourced language in the set, so it wins ties. Restricting the argmax
makes CTC behave like the RNN-T branch, which gets this for free because its
heads are physically separate.

This is also why `language` is **not optional** at the API. It selects a head. A
wrong code transcribes into the wrong script rather than degrading gracefully,
and an unknown code is rejected outright (`validate_language`) because there is
nothing to fall back to.

---

## 4. Architecture: how it all wires into vLLM

```mermaid
flowchart TB
    subgraph offline["① Offline, once"]
        N[".nemo archive<br/>NeMo hybrid checkpoint"]
        N --> CV["convert_indic_conformer.py<br/>rename weights, build tokenizer"]
        CV --> CKPT["model.safetensors<br/>config.json<br/>tokenizer.json<br/>preprocessor_config.json"]
    end

    subgraph entry["② Request entry"]
        REQ["POST /v1/audio/transcriptions<br/>file + language=hi"]
        REQ --> GP["get_generation_prompt<br/>1 placeholder token + audio"]
        GP --> FE["IndicConformerProcessor<br/>ParakeetFeatureExtractor → mel"]
        FE --> NF["num_audio_frames()<br/>mel frames → encoder frames F"]
        NF --> PR["PromptReplacement<br/>1 token → F copies of id 0"]
    end

    subgraph prefill["③ Prefill — the entire transcription"]
        PR --> LG["_length_groups<br/>bucket items by mel length"]
        LG --> ENC["_encode_group → ParakeetEncoder<br/>scatter back to arrival order"]
        ENC --> DEC{"decoder_branch"}
        DEC -->|rnnt| RNNT["RNNTGreedyDecoder.decode"]
        DEC -->|ctc| CTC["ctc_greedy_decode"]
        RNNT --> CARR["_encode_transcript<br/>ids → [F, 8] carrier<br/>id//128, id%128"]
        CTC --> CARR
    end

    subgraph loop["④ Decode loop — replay"]
        CARR --> MS["IndicConformerModelState<br/>_capture_transcripts: carrier → int ids"]
        MS --> GATHER["prepare_inputs<br/>index = position − prompt_len + 1"]
        GATHER --> FWD["forward(forced_token_ids)<br/>id → carrier again"]
        FWD --> LOG["compute_logits<br/>±1e4 one-hot"]
        LOG --> SAMP["sampler emits exactly that id"]
        SAMP --> GATHER
        MR["model_runner<br/>bind_runner_state(model_state, req_states)"] -.->|"method=transcript"| SPEC
        MS -.->|"output_tokens(slots, total_lens, K)"| SPEC["TranscriptSpeculator<br/>drafts K tokens at once"]
        SPEC --> SAMP
    end

    CKPT -.-> ENC
    SAMP --> TXT["detokenize → text"]
```

### 4.1 How vLLM core is used

Almost nothing in the diagram is new machinery. Each box is an existing vLLM
extension point being used as intended — but the model leans on more of core
than a plain decoder-only model does, so it is worth naming each one and the
exact API it depends on.

| Core mechanism | Core file / API | How this model uses it |
| --- | --- | --- |
| `SupportsTranscription` | `model_executor/models/interfaces.py` | `supports_transcription_only = True`, `supported_languages`, and overrides of `validate_language`, `get_generation_prompt`, `get_speech_to_text_config` (30 s clips, 1 s overlap), `get_num_audio_tokens`, `post_process_output`. This is what puts the model on `/v1/audio/transcriptions` and gets long-audio chunking for free. |
| `SupportsMultiModal` | same | `embed_multimodal` / `embed_input_ids` / `get_placeholder_str`. Unusually, the returned "embedding" is not a representation at all — it is the finished transcript in carrier form. |
| `IsAttentionFree` | same | No KV blocks are allocated, and chunked prefill is disabled as a consequence. That second effect is load-bearing: `_capture_transcripts` assumes a prefilling row holds its *whole* prompt in one pass. |
| Multimodal processing | `MULTIMODAL_REGISTRY.register_processor`, `BaseMultiModalProcessor`, `BaseProcessingInfo`, `BaseDummyInputsBuilder`, `PromptReplacement`, `MultiModalFieldConfig.batched(..., keep_on_cpu=True)`, `MultiModalDataParser(target_sr=16000)` | One placeholder token becomes F copies of id 0; `num_frames` and `language_index` stay on CPU because they are only ever read as Python ints. |
| Embedding merge | `model_executor/models/utils._merge_multimodal_embeddings` | Scatters the carrier onto the placeholder positions. It asserts the count matches, which is why a one-frame error in `num_audio_frames` is a hard crash rather than a silent misalignment — see §5 Step 2. |
| `ModelState` (V2 runner only) | `v1/worker/gpu/model_states/__init__.py`, which dispatches on `hasattr(model, "get_model_state_cls")`; `IndicConformerModelState` extends `DefaultModelState` | Per-request transcript storage across engine steps: `prepare_inputs_embeds`, `prepare_inputs`, `prepare_dummy_inputs`, `remove_request`, `output_tokens`, and `supports_prompt_embeds = False`. The forced-id output lives in a persistent `_forced_buffer` because FULL CUDA-graph capture and replay must see the same address. |
| Speculative decoding | `"transcript"` in `SpeculativeMethod` (`config/speculative.py`), `init_speculator` (`v1/worker/gpu/spec_decode/__init__.py`), `BaseSpeculator.bind_runner_state` (`spec_decode/speculator.py`), called from `v1/worker/gpu/model_runner.py` | `TranscriptSpeculator.propose` returns `model_state.output_tokens(...)`. `draft_logits = None` and `draft_token_confidence_probs = None` force greedy verification — a copied-out answer has no draft distribution to rejection-sample against. |
| Sampler / logits path | the ordinary `compute_logits` → sampler path | A ±1e4 one-hot, so no temperature, top-p or penalty the API accepts can perturb an already-decided transcript. |
| Config registry | `_CONFIG_REGISTRY` (`transformers_utils/config.py`), `_CLASS_TO_MODULE` (`transformers_utils/configs/__init__.py`) | `model_type = "indic_conformer"` → `IndicConformerConfig`. |
| Model registry | `_MULTIMODAL_MODELS` (`model_executor/models/registry.py`) | `IndicConformerForTranscription`. |

The `"transcript"` speculative method is the only place this work adds a new
concept to core rather than consuming one. It touches `config/speculative.py`
(the method literal, plus a `_verify_args` branch that zeroes the prompt-lookup
window and points `draft_model_config` at the target, since there is no draft
model), `config/vllm.py`, the speculator registry, and the new no-op
`BaseSpeculator.bind_runner_state` that every other speculator inherits
unchanged.

**Two couplings that are duck-typed, and therefore invisible until server
start.** Both have bitten this model at least once:

- `TranscriptSpeculator.propose` must match `BaseSpeculator.propose`
  name-for-name, because the runner calls it with keyword arguments. A core
  rename of `num_tokens_across_dp` → `dp_sync` once shipped as a `TypeError`
  during warmup. `TestTranscriptSpeculatorContract` now pins the signature.
- `IndicConformerModelState` imports the private `_ID_HIGH` / `_ID_LOW` /
  `_ID_RADIX` constants from the model module, so the two sides of the carrier
  agree on the encoding — but the *width* is a separate constant on each side
  (see §6.1).

---

## 5. Worked example: one 3-second Hindi clip

Now the numbers. Every value below is derived from the code, not invented.

### Step 0 — the request

```bash
curl -s -X POST \
  -F "file=@utterance.wav" -F "model=indicconformer" \
  -F "language=hi" -F "response_format=json" \
  http://localhost:8311/v1/audio/transcriptions
```

`language="hi"` → `config.language_index("hi")`. Counting the language list —
`as, bn, brx, doi, kok, gu, hi, ...` — Hindi is at **index 6**. So:

```
language_index = 6
Hindi's block  = global ids 1536 .. 1791     (6 * 256  to  7 * 256 − 1)
shared blank   = 5632
EOS            = 5633
```

### Step 1 — audio to mel

3.0 s × 16000 Hz = **48000 samples**. The mel front-end uses `hop_length = 160`,
so:

```
num_mel = 1 + 48000 // 160 = 301           # the formula in get_num_audio_tokens
input_features shape = [301, 80]           # 80 mel bins
```

### Step 2 — mel to encoder frames

`num_audio_frames` mirrors the encoder's own subsampling arithmetic exactly —
it has to, because a one-frame disagreement is a hard assert inside
`_merge_multimodal_embeddings`. With `subsampling_factor = 8`, `kernel_size = 3`,
`stride = 2`:

```
num_layers = 8.bit_length() − 1 = 3
add_pad    = (3−1)//2*2 − 3 = −1              ← note: −1, not −2

layer 1:  (301 − 1) // 2 + 1 = 151
layer 2:  (151 − 1) // 2 + 1 =  76
layer 3:  ( 76 − 1) // 2 + 1 =  38

F = 38 encoder frames          (3 s → 38 frames ≈ 12.7 frames/sec)
```

That `−1` is worth its own comment in the source. Using `−2` — the value that
looks right — agrees with the encoder only when every intermediate length happens
to be even, and silently drops the final frame otherwise. Odd lengths like 301
are exactly where it breaks. The regression test at
`tests/models/multimodal/processing/test_indic_conformer.py` pins
`960→120, 1632→204, 1296→162, 570→72` for this reason.

### Step 3 — prompt expansion

The prompt was one placeholder token. `PromptReplacement` expands it into **38
copies of token id 0**. These ids are never embedded — they exist only to reserve
38 sequence positions, which is what caps the transcript length.

### Step 4 — encode

```
padded mel [1, 301, 80]  →  ParakeetEncoder  →  [1, 38, d_model]
```

A batch of one is the easy case. With several requests in flight, `_encode`
does not simply pad everything to the longest item. Real traffic is ragged —
FLEURS utterances run 3.2 s to 27.9 s — and padding a width-32 batch to its
longest clip throws away roughly half the encoder's work.

So `_length_groups` sorts the items by mel length and tries splitting them into
equal-size buckets, scoring each candidate split by its padded work
(`Σ group_size × group's longest`). It keeps the best split only if it beats the
single-batch baseline by `_MIN_SAVING = 0.15`, and never makes a group smaller
than `_MIN_GROUP = 8` — a short tail is folded back into its neighbour rather
than becoming its own narrow launch. Each group is padded and masked by
`_encode_group`, and the results are scattered back into arrival order at the
full padded width, so the caller cannot tell the difference:

```
lengths : [301, 2790, 340, 2650, ...]        ← ragged arrivals
sort    : [301, 340, ..., 2650, 2790]
buckets : [ short ][ medium ][ long ]        ← each padded to its own max
encode  : one encoder call per bucket
scatter : back to arrival order, [batch, max_width, hidden]
```

`_encode` returns hidden states only — the mask is internal to each group.

### Step 5 — greedy transducer decode

The decoder walks the 38 frames. Here are the first six steps by hand, for a
hypothetical utterance. `best` is the argmax over the Hindi head's 257 outputs,
where local id 256 is the blank:

| step | frame | symbols | best | blank? | action | prediction net |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 256 | yes | advance to frame 1 | frozen |
| 1 | 1 | 0 | 256 | yes | advance to frame 2 | frozen |
| 2 | 2 | 0 | **12** | no | **emit 12**, hold frame 2 | steps on local id 12 |
| 3 | 2 | 1 | 256 | yes | advance to frame 3 | frozen |
| 4 | 3 | 0 | **147** | no | **emit 147**, hold frame 3 | steps on local id 147 |
| 5 | 3 | 1 | **88** | no | **emit 88**, hold frame 3 | steps on local id 88 |
| 6 | 3 | 2 | 256 | yes | advance to frame 4 | frozen |

Notice step 5: one encoder frame emitted two tokens. That is the transducer doing
something CTC structurally cannot — CTC is capped at one token per frame forever.

Say the walk finishes with **9 local ids**. The offset is applied once at the
end:

```
local  : [ 12,  147,  88,  30, 201,   5,  99, 176,  44]
+ 1536 :
global : [1548, 1683, 1624, 1566, 1737, 1541, 1635, 1712, 1580]
```

Every one of them lands in `1536..1791` — Hindi's block — by construction.

### Step 6 — hide the answer in the embeddings

The transcript now has to survive until the decode loop, and the only channel
from prefill to decode is the multimodal embeddings. So the ids are laid over the
38 placeholder slots, EOS-padded, and split into two base-128 digits:

```
slot :    0     1     2     3     4     5     6     7     8  |   9  ...  37
id   : 1548  1683  1624  1566  1737  1541  1635  1712  1580  | 5633 ... 5633
                                                             └── EOS padding ──┘

carrier[slot] = [ id // 128 , id % 128 , 0, 0, 0, 0, 0, 0 ]     ← 8 wide

slot 0 :  1548 = 12 * 128 + 12   →  [12.0, 12.0, 0, 0, 0, 0, 0, 0]
slot 1 :  1683 = 13 * 128 + 19   →  [13.0, 19.0, 0, 0, 0, 0, 0, 0]
slot 9 :  5633 = 44 * 128 +  1   →  [44.0,  1.0, 0, 0, 0, 0, 0, 0]

final tensor: [38, 8]
```

### Step 7 — replay, one step at a time

`IndicConformerModelState` reads the carrier back into an int32 buffer and
records `prompt_len = 38`. Then on every engine step:

```
index = position − prompt_len + 1
```

The final prompt position (37) maps to transcript index 0 — the model consumes
the whole prompt and then emits token 0. Step by step:

| engine step | position | index | forced id | sampler emits |
| --- | --- | --- | --- | --- |
| 1 | 37 | 0 | 1548 | 1548 |
| 2 | 38 | 1 | 1683 | 1683 |
| … | … | … | … | … |
| 9 | 45 | 8 | 1580 | 1580 |
| 10 | 46 | 9 | **5633** | **EOS → request finishes** |

`forward` re-encodes the forced id into the same 8-wide carrier (branch-free and
static-shaped, so it is CUDA-graph capturable), and `compute_logits` decodes it
and scatters a one-hot:

```python
logits = torch.full((n, vocab_size), -1e4)
logits.scatter_(1, token_ids.unsqueeze(1), +1e4)
```

A margin of `2e4` is wide enough that any temperature, top-p or penalty the API
accepts leaves the argmax intact. A transcript that is already decided cannot be
corrupted by sampling parameters.

### Step 8 — text

The tokenizer maps `1548 → "▁न"`, and so on. The word-initial marker decodes to
a space, so the raw text has a leading one; `post_process_output` is a plain
`text.strip()`, which clears it along with any trailing whitespace.

```json
{"text": "नमस्ते दुनिया"}
```

---

## 6. Two things that look like hacks and are not

### 6.1 Why `hidden_size = 8`, and why base 128

`hidden_size` in this config is **not a model dimension**. The encoder's real
width is `encoder_config["hidden_size"]`. The `8` is the width of a *courier* —
a tensor whose only job is to move already-decided integers from prefill to the
sampler through a pathway that only carries floats.

Why not just store the id directly as a float? Because bf16 — the default serving
dtype — has an **8-bit mantissa**, so it can represent integers exactly only up
to 256. Id 5633 would not survive the round trip. Splitting into two base-128
digits keeps both halves under 128, and therefore exact in bf16, fp16 and fp32
alike:

```
5633  →  [44, 1]      44 < 128 ✓    1 < 128 ✓     exact in every dtype
```

Only 2 of the 8 channels are used; the rest is padding to a friendlier shape.

One wrinkle worth knowing before you edit either side. `config.hidden_size = 8`
is documented as the carrier width, but **the model never reads it**: the width
the code actually uses is the module-level constant `CARRIER_WIDTH = 8` in
`indic_conformer.py`. They are two independent 8s. The *encoding* is shared —
`IndicConformerModelState` imports `_ID_HIGH`, `_ID_LOW` and `_ID_RADIX`
straight from the model module, so those cannot drift — but the width can, and
nothing would complain.

### 6.2 Speculative decoding when there is nothing to speculate about

A 123-token transcript costs 123 sequential engine steps. Each step does
essentially no maths — the answer is already in a buffer — so it is 123 rounds of
pure scheduler overhead.

Speculative decoding normally uses a cheap draft model whose guesses a big model
verifies, and you win when the guesses are usually right. Here the "draft" is the
finished transcript itself, read straight out of the model state. And because the
model *forces* those very ids at those very positions, **verification accepts
100% by construction, not by luck** — `vllm:spec_decode_*` should always show
accepted equal to drafted.

Measured on one RTX 4090, 16.3 s Nepali clip, 30 warm serial requests. These
numbers predate the `gather_head` hoist and the encoder length bucketing, so
treat the ratio as the point and the absolute figures as a floor:

| | off | `num_speculative_tokens: 128` |
| --- | --- | --- |
| e2e latency | 76.0 ms | **3.2 ms** |
| decode | 72.5 ms | 1.0 ms |
| prefill | 2.5 ms | 1.3 ms |
| 16 concurrent | 212 ms | 69 ms |

Transcripts are byte-identical either way — this is overhead removal, not an
approximation. A ~24× win for a 103-line speculator.

---

## 7. What got faster, and why

The integration has been through one round of optimisation since it first
worked. None of it changed a single output token — every change below removes
work that was never contributing to the answer. Three things got faster, in
descending order of how much they matter.

### 7.1 The output head is gathered once, not once per step

This is the big one, because it sits in the innermost loop.

`RNNTJoint` stores all 22 language heads stacked in one parameter, and each lane
indexes its own. The obvious way to write that is to index inside `forward`:

```python
# before — inside the step loop
weight = self.head_weight[language_index]        # [batch, num_local, joint]
bias = self.head_bias[language_index]
return torch.baddbmm(bias.unsqueeze(1), joint.unsqueeze(1), weight.transpose(1, 2))
```

`self.head_weight[language_index]` is an **advanced index, so it allocates and
copies** — it is not a view. At batch 8 with 257 local tokens and a 640-wide
joint, that is `8 × 257 × 640 × 4 B ≈ 5 MB` copied per step, plus the transpose,
plus two extra kernel launches. And it was pure waste: a lane's language cannot
change mid-utterance, so the same 5 MB was being copied to produce the same
bytes on every one of up to `num_frames × (1 + max_symbols)` iterations.

`gather_head` hoists it out of the loop and hands `forward` the already-gathered
`(weight, bias)` pair:

```python
# after — once, before the loop
head = self.joint.gather_head(language_index)
...
logits = self.joint(current, prediction, head)   # baddbmm, nothing else
```

The decode loop is **host-bound** — its per-step work is tiny and it is
sequential, so what limits it is how many kernels the CPU can launch, not how
much arithmetic the GPU does. Deleting a 5 MB copy and two launches per step
from a loop like that is worth far more than the FLOP count suggests.

### 7.2 The token write dropped a read-modify-write

Same loop, smaller win. The emission used to preserve the old value for
non-emitting lanes:

```python
tokens[lane, slot] = torch.where(emit, best, tokens[lane, slot])   # before
tokens[lane, slot] = best                                          # after
```

The old line is three kernels — gather the current value, select, scatter — to
protect slots that, as §2.3 explains, are never read back anyway. The `written`
counter is the thing that commits a slot, so an unconditional write is already
correct. Two fewer launches per step on the same host-bound loop.

### 7.3 The encoder stopped padding everything to the longest clip

This one only shows up under batching, and then it is large.

`_encode` used to pad every item in the batch to the single longest and run one
encoder call. The encoder's cost is proportional to padded width, so a batch
holding one 27.9 s clip charges *every* other request in it for 27.9 s of audio.
Real traffic is ragged — FLEURS utterances run 3.2 s to 27.9 s — so most of that
work computes attention over zeros.

`_length_groups` sorts by length and encodes similar lengths together, scoring a
candidate split by its total padded work:

```
work = Σ over groups of (group size × that group's longest item)
```

Take 32 requests spread evenly over 3.2–27.9 s. One padded batch costs
`32 × 27.9 = 892` length-units. Split into four groups of 8, the groups top out
at roughly 8.8, 15.2, 21.5 and 27.9 s, so the cost is
`8 × (8.8 + 15.2 + 21.5 + 27.9) ≈ 587` — about **a third of the encoder's work
gone**, and more than that on the heavier-tailed distributions the code comment
was measured against.

The trade is more encoder launches, which is why the split is not unconditional:
groups never go below `_MIN_GROUP = 8` (a short tail is folded back into its
neighbour rather than becoming its own narrow launch), and the split is only
taken if it beats the single-batch baseline by `_MIN_SAVING = 0.15`. A batch of
similar-length clips finds no worthwhile split and runs exactly as before, in
one call.

Note the shape of the two wins: §7.1 and §7.2 make each *step* cheaper on a
loop whose length is set by the audio, while §7.3 makes each *batch* cheaper.
The speculator in §6.2 is a third kind — it reduces the number of steps. They
compose.

### Not a speedup: the `dp_sync` rename

One other change in the same batch is easy to mistake for optimisation.
`TranscriptSpeculator.propose` had its `num_tokens_across_dp` parameter renamed
to `dp_sync` (now a `DPSyncState`). That is a compatibility fix chasing a core
signature change, not a performance change — see the duck-typing note in §4.1.

---

## 8. Try it yourself

```bash
# 1. Convert the NeMo checkpoint (once).
python examples/others/convert_indic_conformer.py \
    --nemo indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
    --out ./indic-conformer-600m

# 2. Serve.
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve ./indic-conformer-600m \
    --served-model-name indicconformer \
    --port 8311 --dtype bfloat16 --max-model-len 1024 \
    --speculative-config '{"method": "transcript", "num_speculative_tokens": 128}'

# 3. Transcribe.
curl -s -X POST \
  -F "file=@utterance.wav" -F "model=indicconformer" \
  -F "language=hi" -F "response_format=json" \
  http://localhost:8311/v1/audio/transcriptions
```

`VLLM_USE_V2_MODEL_RUNNER=1` is **required**, not a preference: the per-request
transcript lives on a `ModelState`, which only the V2 runner has. The model
raises at construction otherwise.

`--speculative-config` is optional; drop it and the server behaves identically,
only ~24× slower per request.

---

## 9. Where to go next

**In this repo**

- [`design/indic_conformer.md`](indic_conformer.md) — the full specification:
  checkpoint conversion, the tokenizer's PUA disambiguation trick, precision
  notes, every vLLM machinery dependency.
- [`indic_conformer_rnnt.py`](../../vllm/model_executor/models/indic_conformer_rnnt.py)
  — the decoders. 265 lines; readable start to finish.
- [`configs/indic_conformer.py`](../../vllm/transformers_utils/configs/indic_conformer.py)
  — the vocabulary layout and language ordering. The order is load-bearing.
- [`v1/worker/gpu/model_states/indic_conformer.py`](../../vllm/v1/worker/gpu/model_states/indic_conformer.py)
  — 156 lines: the transcript buffer, the forced gather, and `output_tokens`.
  Read it alongside `spec_decode/transcript.py`; the two share one index
  calculation and must not disagree about it.
- [`tests/.../test_indic_conformer.py`](../../tests/models/multimodal/processing/test_indic_conformer.py)
  — 323 lines. The frame arithmetic and id-carrier invariants, plus
  `TestEncoderLengthGroups` (the length partition never loses or duplicates an
  item, and small batches stay in a single encoder call) and
  `TestTranscriptSpeculatorContract` (the `propose` signature matches
  `BaseSpeculator.propose` name-for-name).

**External**

- [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
  — the upstream model card.
- [Graves, *Sequence Transduction with Recurrent Neural Networks* (2012)](https://arxiv.org/abs/1211.3711)
  — the RNN-T paper.
- [Graves et al., *Connectionist Temporal Classification* (2006)](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
  — the CTC paper.
- [Gulati et al., *Conformer: Convolution-augmented Transformer for Speech Recognition* (2020)](https://arxiv.org/abs/2005.08100)
  — the encoder.
- [*Speed of Light Exact Greedy Decoding for RNN-T on GPU* (2024)](https://arxiv.org/html/2406.03791v1)
  — why batched greedy decoding is written the way it is here.
