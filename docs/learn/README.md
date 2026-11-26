# Learning Ember — a guided tour

This folder explains the project in plain language, one chapter per milestone. You don't need
to know anything about inference engines to start; each chapter builds on the previous one.

| Read | What it covers |
|---|---|
| [00 — The big picture](00-big-picture.md) | What an LLM inference engine is; tokens, prefill/decode, the KV cache, batching, and why GPUs are usually waiting on memory |
| [01 — M0: Foundations](01-m0-foundations.md) | Setting up the toolchain, measuring the GPU, and the surprise that changed our precision plan |
| [02 — M1: A correct forward pass](02-m1-forward-pass.md) | Building the model from scratch and proving it matches Hugging Face exactly |
| [03 — M2: Serving](03-m2-serving.md) | Batching, sampling, the HTTP API, and the first race against vLLM and llama.cpp |
| [04 — M3: Paged KV cache and continuous batching](04-m3-paged-kv-continuous-batching.md) | Memory pages for the KV cache, a scheduler that lets requests join every step, preemption, and why long prompts didn't get faster |
| [05 — M3.5: fp16 weights and Qwen3.5](05-m3.5-fp16-weights-and-qwen3.5.md) | Storing weights in half precision with a custom kernel, why a faster kernel made steps slower, and serving a hybrid DeltaNet model |
| [06 — M4: Kernels and CUDA graphs](06-m4-kernels-and-cuda-graphs.md) | A paged attention kernel, recording the decode step as a CUDA graph, transposed weights for faster matmuls, a fused DeltaNet update, and what it all did to serving |
| [07 — M5: Chunked prefill, prefix caching, scheduling](07-m5-chunked-prefill-and-scheduling.md) | Cutting long prompts into pieces so other users keep streaming; computing shared prompt beginnings once, and why hybrid models need state snapshots for it; choosing who waits when the server is behind |
| [Glossary](glossary.md) | Every term in one place |
| [Interview stories](../STORIES.md) | The problems we hit and how we solved them, written to retell in an interview |

Where the "official" records live:

- **[DESIGN.md](../DESIGN.md)**: the plan: architecture, invariants, failure modes, and milestones.
- **[ADR/](../ADR/)**: one file per big decision, with the options we rejected and why.
- **[EVIDENCE.md](../EVIDENCE.md)**: every measured number, with the exact command, commit
  and limitations. If a number is not there, we have not measured it.

## How these docs are maintained

At the end of every milestone (and at notable stages inside one):

1. a new chapter here (what we built, the concepts, what went wrong, what the numbers mean,
   likely interview questions),
2. new entries in [STORIES.md](../STORIES.md) for anything worth retelling,
3. the milestone ticked in DESIGN.md, and the numbers in EVIDENCE.md,
4. everything committed and pushed.

Each chapter ends with a **"Check yourself"** list. If you can answer those questions in your
own words, you understand that milestone well enough to defend it.
