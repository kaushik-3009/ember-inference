# Glossary

**ADR (Architecture Decision Record).** A short document recording one significant decision: context, options,
what we chose, consequences. Lives in `docs/ADR/`.

**Attention.** The layer part that lets each token read information from earlier tokens.

**bf16 / fp16 / fp32.** Number formats. fp32 = 32-bit float (precise, 4 bytes). fp16 and bf16 =
16-bit floats (2 bytes). bf16 has fp32's range but less precision; fp16 has more precision but
a smaller range. Our GPU has no native bf16 math.

**Batch.** A group of requests processed together in one forward pass.

**Block (KV block).** A fixed-size chunk of KV cache (e.g. 16 tokens' worth) handed out by the
paged allocator.

**cuBLAS.** NVIDIA's library of matrix-multiply routines. PyTorch calls it for `x @ W`.

**CUDA graph.** A recorded sequence of GPU kernel launches that can be replayed with one call,
cutting the CPU-side launch overhead.

**Decode.** Generating one new token per step after the prompt is processed.

**Embedding.** The vector a token id is turned into at the start of the model.

**EOS (end of sequence).** A special token meaning "I'm done".

**Forward pass.** Running inputs through every layer of the model once.

**GEMM / GEMV.** General matrix-matrix / matrix-vector multiply. Decode with batch 1 is GEMV-like.

**Golden test.** A test comparing our outputs with stored reference outputs (from Hugging Face).

**GQA (grouped-query attention).** Several query heads share one K/V head (Qwen3-0.6B: 16 query heads,
8 KV heads), which halves KV-cache size.

**Greedy decoding.** Always pick the highest-scoring token. Deterministic, which is why the golden
tests use it.

**Head-of-line blocking.** A request stuck waiting behind others that arrived first and are slow.

**Host / device.** Host = CPU and its RAM; device = GPU and its memory.

**Kernel.** A function that runs on the GPU. "Launching a kernel" has a fixed CPU cost (~10 µs).

**KV cache.** Stored keys and values of past tokens so attention doesn't recompute them.

**Logits.** The raw scores for every vocabulary token at a position. Softmax turns them into
probabilities.

**lm_head.** The final matrix mapping a hidden vector to logits. In Qwen3 it shares weights
with the embedding ("tied").

**Memory-bound / compute-bound.** Whether a kernel's speed is limited by moving bytes or by doing math.

**MLP / SwiGLU.** The feed-forward part of a layer. SwiGLU = `down(silu(gate(x)) × up(x))`.

**p50 / p99.** Median / 99th percentile of a latency distribution.

**Prefill.** Processing the whole prompt in one forward pass.

**QK-norm.** Qwen3 normalizes each attention head's query and key vectors before RoPE.

**RMSNorm.** A normalization: divide a vector by its root-mean-square, then scale.

**RoPE (rotary position embedding).** Encodes a token's position by rotating its query/key vectors by
an angle that depends on the position.

**Roofline.** A model of performance: time ≈ max(bytes ÷ bandwidth, FLOPs ÷ compute rate).

**Safetensors.** A simple, safe file format for model weights.

**Sampling.** Choosing the next token from the probabilities: temperature (sharpen/flatten),
top-k (keep the k best), top-p (keep the smallest set with probability ≥ p).

**Scheduler.** Decides which requests run in the next step.

**SLO (service-level objective).** A latency target, e.g. "p99 TTFT ≤ 2 s".

**SSE (server-sent events).** The streaming format OpenAI-style APIs use: `data: {...}` lines.

**Static vs continuous batching.** Static: a batch runs until all its members finish.
Continuous: requests join and leave between every step.

**Tensor cores.** Special matrix-math units on newer NVIDIA GPUs. Our GTX 1650 Ti has none, which
matters a lot (chapter 01).

**Throttling.** The GPU lowering its clock speed (here, often because it's idle waiting on the CPU).

**TTFT / TPOT / ITL.** Time to first token / time per output token / inter-token latency.

**Triton.** A Python-like language for writing GPU kernels. We use it for custom kernels.

**WSL2.** Windows Subsystem for Linux: a Linux virtual machine on Windows, where Ember runs.
