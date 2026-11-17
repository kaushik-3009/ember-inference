# 00 — The big picture

## What problem are we solving?

A large language model (LLM) is a big function: you give it some text, and it gives you a
probability for every possible next piece of text. "Running" a model, as opposed to training it,
is called **inference**. An **inference engine** is the software that does this efficiently,
for many users at once, on a GPU.

vLLM, SGLang, TensorRT-LLM and llama.cpp are the famous inference engines. **Ember** is ours,
built from scratch, so we understand (and can defend in an interview) every piece.

## Tokens

Models don't read letters or words; they read **tokens**, chunks of text from a fixed
vocabulary. Qwen3's vocabulary has 151,936 tokens. "The capital of France is" becomes 5 tokens.
The **tokenizer** converts text → token ids (numbers) and back.

## One forward pass

The model is a stack of identical **layers** (Qwen3-0.6B has 28). Each token starts as a vector
of 1,024 numbers (its **embedding**) and every layer updates those numbers:

```
token ids → embedding → [layer 1] → [layer 2] → … → [layer 28] → final norm → lm_head → logits
```

Inside each layer there are two parts:

- **Attention** lets each token look at the earlier tokens and pull in information from them.
  This is how "is" knows we were talking about France.
- **MLP** (feed-forward) transforms each token's vector on its own.

At the end, **lm_head** turns the last token's vector into **logits**: one score per vocabulary
entry (151,936 numbers). The highest score is the model's best guess for the next token.

Running the input through all layers once is a **forward pass**.

## Generating text: prefill, then decode

To generate an answer, we repeat:

1. **Prefill**: run the whole prompt through the model once. This yields the first new token.
2. **Decode**: feed that one new token back in, get the next one, and repeat until a stop
   token or a length limit.

Prefill processes many tokens at once, which makes it a heavy math job. Decode processes **one token
per step** per user, and there may be hundreds of steps.

## The KV cache

Attention needs, for every earlier token, two vectors called its **key (K)** and **value (V)**.
Recomputing them for the whole history at every decode step would be wasteful, so we compute them
once and **cache** them. That's the **KV cache**.

The KV cache is big. For Qwen3-0.6B it is 112 KiB per token in fp16 (28 layers × 2 (K and V) ×
8 heads × 128 numbers × 2 bytes). A 2,000-token conversation needs ~224 MB of cache, on a GPU
with only 4 GB total. **Managing this memory well is the central problem of LLM serving.** That's
what milestones M3 and M5 are about.

## Why the GPU is usually waiting on memory

A GPU can do arithmetic much faster than it can fetch numbers from its memory. On our GTX 1650 Ti:

- memory bandwidth: ~181 GB/s (measured, E-1)
- arithmetic: ~2.7 trillion fp32 operations per second (measured, E-2)

During decode, each step must read **all model weights** (2.4 GB in fp32) to produce **one
token** per user. Reading 2.4 GB at 181 GB/s takes ~13 ms, so a single user can't exceed
~76 tokens/s no matter how fast the arithmetic is. We call decode **memory-bound**.

The trick everyone uses is **batching**: if 8 users decode together, the weights are read once
and used 8 times. Same memory traffic, 8× the tokens. This is why serving engines obsess over
batching.

A **roofline** is the simple model behind this reasoning. A kernel is limited either by memory
(bytes moved ÷ bandwidth) or by compute (math ÷ FLOP rate), whichever is slower.

## Batching, from naive to clever

- **Static batching** (our M2): collect a group of requests, run them together until *all* of
  them finish, then take the next group. Simple, but a new request may wait a long time, and
  finished requests waste their slot.
- **Continuous batching** (M3): after *every* decode step, finished requests leave and waiting
  ones join. Much better latency and utilization. This is what vLLM popularised.
- **Paged KV cache** (M3): instead of reserving one big contiguous block of cache per request
  (sized for the longest possible answer), hand out small fixed-size **blocks** as needed, like
  an operating system's virtual memory pages. Far less waste, so more users fit at once.

## How we measure "fast"

| Metric | Meaning | Who cares |
|---|---|---|
| **TTFT** (time to first token) | request sent → first token received | the user waiting for the reply to start |
| **TPOT** (time per output token) | average gap between tokens after the first | how fast the text "types" |
| **ITL** (inter-token latency) | each individual gap between streamed chunks | smoothness |
| **Throughput** | tokens per second across all users | cost: how many users one GPU serves |
| **p50 / p99** | median / the worst 1% | p99 is what angry users experience |
| **Max rate under an SLO** | highest request rate where p99 TTFT and TPOT stay under targets | the headline capacity number |

## Correctness first

A fast engine that produces different text from the real model is useless. Ember's rule: every
change must keep the **golden tests** passing. They compare our outputs against Hugging Face
`transformers` (the reference implementation) on 50 fixed prompts. Chapter 02 explains how.

## The roadmap

| Milestone | Idea |
|---|---|
| M0 | Tools, tests, and measuring the GPU |
| M1 | A correct model, matched to Hugging Face |
| M2 | Serve it over HTTP; static batching; first comparison with vLLM and llama.cpp |
| M3 | Paged KV cache + continuous batching |
| M3.5 | A second, newer model (Qwen3.5, a "hybrid" architecture) + our first custom GPU kernel |
| M4 | Custom Triton kernels + CUDA graphs |
| M5 | Prefix caching, chunked prefill, scheduling policies |
| M6 | Speculative decoding + quantization |
| M7 | Full benchmark report |

## Check yourself

1. Why is decode memory-bound but prefill compute-heavy?
2. What does the KV cache store, and why is it worth the memory?
3. Why does batching help decode throughput so much?
4. What is the difference between TTFT and TPOT?
5. What problem does a paged KV cache solve that a contiguous one doesn't?
