# 02 — M1: A correct forward pass

**Goal:** implement Qwen3-0.6B ourselves (no `transformers` in the serving path) and *prove*
it computes exactly what the reference implementation computes.

## What we built

| File | What it does |
|---|---|
| `ember/config.py` | Reads the model's `config.json` and refuses features we don't support yet (better a loud error than silently wrong output) |
| `ember/weights.py` | Streams weights from the `.safetensors` file straight onto the GPU, one tensor at a time |
| `ember/model/layers.py` | The building blocks: RMSNorm, RoPE, attention, SwiGLU |
| `ember/model/qwen3.py` | The 28-layer model, wired together |
| `ember/kv/contiguous.py` | The simplest KV cache: one big array per sequence |
| `ember/generate.py` | The greedy loop: prefill, then decode one token at a time |
| `ember/tokenizer.py` | Tokenizer, chat template, and a detokenizer that never prints half a character |

## The concepts, layer by layer

- **RMSNorm** rescales each vector so its "size" is ~1, then multiplies by learned weights.
  Keeps numbers stable across 28 layers.
- **QK-norm** (a Qwen3 feature) applies RMSNorm to each attention head's query and key before
  using them.
- **RoPE** encodes *position* by rotating query/key vectors by an angle that grows with the
  position. The useful property (which we test): the attention score between two tokens depends
  only on *how far apart* they are.
- **Grouped-query attention (GQA)** gives 16 query heads but only 8 key/value heads, each shared
  by 2 query heads. That halves the KV cache.
- **SwiGLU MLP**: `down(silu(gate(x)) × up(x))`.
- **Tied embeddings**: the same matrix turns tokens into vectors at the start and vectors into
  logits at the end. The file stores it twice; we load it once (saving 300 MB of GPU memory)
  after checking the two copies are bit-identical.

## How we proved correctness (the golden tests)

1. A script runs Hugging Face `transformers` once on 50 fixed prompts and saves the results
   (logits and 32 greedy tokens each) as **fixtures**.
2. Our tests run Ember on the same prompts and compare.

Results (E-5):

- **Logits identical bit for bit** (max difference 0.0), across the full 151,936-entry
  vocabulary.
- **50/50 prompts produce identical tokens**, including one where the top two candidates
  differed by only 0.0004. Any real bug would flip a token there.
- The tokenizer and chat template match HF on all 50.

Two more test layers:

- **Tiny-model tests (CPU):** HF builds a 3-layer random model, we load it, and both must agree.
  No downloads needed, so these run on GitHub's CI.
- **Chunked prefill test:** feeding the prompt in pieces (1 token at a time, or 7+1+13+19) must
  give the same logits as all at once. This proves positions are handled correctly.

**An honest caveat:** "bit-identical" works here because Ember and HF make the *same* cuBLAS
calls in the same order. That proves the math is right. It doesn't prove robustness to different
kernels; that's what the tolerance-based tests later are for ([ADR-0003](../ADR/0003-numerics-fp16-and-golden-reference.md)).

## The first speed measurement (E-6)

- Single user: **21.5 tokens/s** at 128-token context. The memory-bandwidth ceiling is ~76 tok/s,
  so we're at about 33%.
- HF transformers on the same GPU: 15.9 (eager) / 16.2 (sdpa) tok/s. At 1,024 context, HF's
  `sdpa` beat us (19.3 vs 17.1), because our attention copies the KV cache every step.

## The story: the GPU was napping

Repeated runs gave anywhere from 13.6 to 21.6 tok/s. Sampling GPU clocks during the runs showed
the clock dropping from 1,890 MHz to as low as 945 MHz, with the reason "GPU idle". Each decode
step launches ~1,500 small GPU kernels from Python. The CPU can't feed the GPU fast enough, so
the GPU idles, the driver lowers its clock, and everything gets slower still.

Lessons:

- The decode step is **host-bound** (limited by CPU-side overhead). CUDA graphs (M4) are the fix.
- Benchmarks on a laptop GPU must **record clocks** and report the **spread**, not the best run.
  Every benchmark now samples clocks automatically.

## Check yourself

1. What do the golden tests compare, and why is greedy decoding used for them?
2. Why is a prompt with a 0.0004 top-2 margin such a good test case?
3. What does the chunked-prefill test prove?
4. Why was our decode only 33% of the bandwidth ceiling?
5. Why must a laptop-GPU benchmark report clocks and min/max?
