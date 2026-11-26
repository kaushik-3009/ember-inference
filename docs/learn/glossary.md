# Glossary

**ADR (Architecture Decision Record).** A short document recording one significant decision: context, options,
what we chose, consequences. Lives in `docs/ADR/`.

**Attention.** The layer part that lets each token read information from earlier tokens.

**Batch.** A group of requests processed together in one forward pass.

**bf16 / fp16 / fp32.** Number formats. fp32 = 32-bit float (precise, 4 bytes). fp16 and bf16 =
16-bit floats (2 bytes). bf16 has fp32's range but less precision; fp16 has more precision but
a smaller range. Our GPU has no native bf16 math.

**Block (KV block).** A fixed-size chunk of KV cache (e.g. 16 tokens' worth) handed out by the
paged allocator.

**Block table.** The list of KV block numbers a sequence owns, in order. Token *t* lives in block
`table[t // 16]` at offset `t % 16`.

**cuBLAS.** NVIDIA's library of matrix-multiply routines. PyTorch calls it for `x @ W`.

**CUDA graph.** A recorded sequence of GPU kernel launches that can be replayed with one call,
cutting the CPU-side launch overhead.

**Decode.** Generating one new token per step after the prompt is processed.

**Embedding.** The vector a token id is turned into at the start of the model.

**EOS (end of sequence).** A special token meaning "I'm done".

**Forward pass.** Running inputs through every layer of the model once.

**Fragmentation (internal).** Memory handed out but unused, e.g. the empty end of a sequence's last
KV block (at most 15 slots with 16-token blocks).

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

**lm_head.** The final matrix mapping a hidden vector to logits. In Qwen3 it shares weights
with the embedding ("tied").

**Logits.** The raw scores for every vocabulary token at a position. Softmax turns them into
probabilities.

**Memory-bound / compute-bound.** Whether a kernel's speed is limited by moving bytes or by doing math.

**MLP / SwiGLU.** The feed-forward part of a layer. SwiGLU = `down(silu(gate(x)) × up(x))`.

**p50 / p99.** Median / 99th percentile of a latency distribution.

**Preemption (recompute).** When the KV pool is full, pause a running sequence, free its blocks, and
later re-prefill its prompt plus what it already generated. The alternative, *swap*, copies blocks
to CPU memory instead.

**Prefill.** Processing the whole prompt in one forward pass.

**Profiling run.** At startup, running the worst-case step once and measuring its peak memory, to
know how much is left for the KV pool.

**QK-norm.** Qwen3 normalizes each attention head's query and key vectors before RoPE.

**Ragged batch.** A batch whose sequences contribute different numbers of tokens (a 500-token prompt
and twenty 1-token decodes), flattened without padding.

**RMSNorm.** A normalization: divide a vector by its root-mean-square, then scale.

**Roofline.** A model of performance: time ≈ max(bytes ÷ bandwidth, FLOPs ÷ compute rate).

**RoPE (rotary position embedding).** Encodes a token's position by rotating its query/key vectors by
an angle that depends on the position.

**Safetensors.** A simple, safe file format for model weights.

**Sampling.** Choosing the next token from the probabilities: temperature (sharpen/flatten),
top-k (keep the k best), top-p (keep the smallest set with probability ≥ p).

**Scheduler.** Decides which requests run in the next step.

**SLO (service-level objective).** A latency target, e.g. "p99 TTFT ≤ 2 s".

**Slot / slot mapping.** A slot is one token's place in the KV pool: `block_id * 16 + offset`. The
slot mapping tells the model where to write each new token's K/V.

**SSE (server-sent events).** The streaming format OpenAI-style APIs use: `data: {...}` lines.

**Static vs continuous batching.** Static: a batch runs until all its members finish.
Continuous: requests join and leave between every step.

**Tensor cores.** Special matrix-math units on newer NVIDIA GPUs. Our GTX 1650 Ti has none, which
matters a lot (chapter 01).

**Throttling.** The GPU lowering its clock speed (here, often because it's idle waiting on the CPU).

**Triton.** A Python-like language for writing GPU kernels. We use it for custom kernels.

**TTFT / TPOT / ITL.** Time to first token / time per output token / inter-token latency.

**WSL2.** Windows Subsystem for Linux: a Linux virtual machine on Windows, where Ember runs.


**W16A32.** Weights stored in 16-bit (fp16), activations and all arithmetic in 32-bit (fp32). It halves weight memory and keeps fp32 accuracy (chapter 05).

**GEMV.** Matrix × vector: a matmul with a single input row. Its speed is set by how fast the weights can be read, not by arithmetic.

**Dequantize.** Convert stored low-precision weights back to the compute precision (here fp16 → fp32) before multiplying.

**CUDA-graph replay (benchmarking).** Record many GPU calls once, then replay them back to back. Used to time kernels without the GPU idling or the host getting in the way.

**Linear attention.** Attention replaced by a fixed-size running state that is updated each token. Memory doesn't grow with context length.

**Gated DeltaNet.** The linear-attention layer in Qwen3.5. Each token decays the state (the "gate"), then writes only the *error* between the value and the state's current prediction (the "delta rule").

**Hybrid model.** A model mixing layer types. Qwen3.5-0.8B has 18 DeltaNet + 6 attention layers, so each sequence needs both a KV cache and a fixed state.

**State slot.** A preallocated piece of GPU memory holding one sequence's DeltaNet state (~19 MiB for Qwen3.5-0.8B). Plays the role for hybrid layers that KV blocks play for attention.

**Two-resource admission.** Hybrid-model scheduling rule: a waiting request is admitted only if there are enough free KV blocks *and* a free state slot.

**I4b.** Invariant for hybrid models: each running sequence holds exactly one state slot, no slot has two owners, and free + held slots = total.

**Gather / scatter.** Copy rows *from* scattered places into one packed tensor (gather), or write packed rows back to their scattered places (scatter). Used to batch decode rows whose states live in different slots.

**Break-even length.** The sequence length at which two models cost the same memory per sequence. Qwen3.5-0.8B vs Qwen3-0.6B: ~200 tokens (19.3 MiB fixed state ÷ 100 KiB/token KV saved).

**Sticky CUDA error.** A GPU fault (e.g. an illegal memory access) that poisons the CUDA context: every later GPU call in that process fails too, until the process restarts.

**Host-bound / launch-bound.** The GPU finishes each kernel and waits for the CPU to launch the next one. Step time is set by the number of launches (~30–40 µs each here), not by GPU work (chapter 06).

**Bucket (CUDA graphs).** One recorded graph per batch size (1, 2, 4, 8, 12, 16, 24, 32 ...). A step uses the smallest bucket that fits, and the extra rows are padding.

**Padding row / scratch block / scratch slot.** A padding row is a dummy row added to fill a bucket. Its K/V and DeltaNet state go to one reserved KV block and one reserved state slot that the allocators never hand out, so they can't corrupt a real sequence.

**Graph memory pool.** Private GPU memory holding a CUDA graph's temporary tensors. It stays reserved, so it is measured at startup and subtracted from the KV budget.

**Online softmax.** Computing softmax in one pass over the scores by keeping a running max and running sum, and rescaling earlier partial results when a bigger score appears. The core of FlashAttention.

**Flash-decoding (split context).** Splitting one request's context into partitions processed by separate GPU programs, then merging their partial softmax results. It keeps the GPU busy when there are few requests.

**Split-K.** Splitting a matmul's input dimension (K) across programs and adding the partial sums afterwards. Ember adds them in a fixed order so results are deterministic.

**K-major (transposed) weights.** Storing a weight matrix so that one input feature's weights for all outputs are contiguous. It makes coalesced loads and the rank-1 kernel possible.

**Rank-1 update kernel.** A matmul written as a sum over k of (column x[:, k]) × (row W[k, :]). Pure multiply-adds with no cross-thread reductions; best for 1–4 rows.

**Kernel fusion.** Doing several operations in one kernel so intermediate data stays in registers instead of round-tripping through GPU memory (e.g. the fused DeltaNet decode update).

**JIT (just-in-time) compilation.** Compiling code the first time it runs, not ahead of time. Triton compiles each kernel on first call, which can take ~1 s (chapter 06, E-16).

**`tl.constexpr` / specialization.** A Triton kernel argument baked into the compiled code. Every new value compiles a new variant, so constexprs must come from a small fixed set. Triton also specializes plain integers (e.g. "divisible by 16") unless told `do_not_specialize`.

**Cold vs warm cache (kernels).** Triton saves compiled kernels on disk. A warm cache makes later runs fast and can hide compile stalls that a fresh deployment would hit.

**Step trace.** Ember's optional per-step log (`EMBER_STEP_TRACE`): rows, prompt tokens, and host launch / GPU wait / accept times for every engine step.

**Register spill.** When a GPU kernel needs more registers than a thread can have, the compiler stores the extra values in (much slower) local memory. Many spills can make a kernel slower than the library it was meant to beat (E-19).

**Roofline (check).** The fastest a piece of work could possibly run: its FLOPs divided by the peak FLOP rate, or its bytes divided by the peak memory bandwidth, whichever is larger. Comparing a measured time to it tells you how much room is left.

**Chunked prefill.** Processing a long prompt over several engine steps, a piece per step, so the requests that are generating keep getting tokens in between (M5, E-22).

**Prefix caching.** Keeping the KV blocks of prompts after they finish, named by a chain hash of their tokens, so a later prompt that starts with the same tokens reuses them instead of recomputing (M5, E-23, ADR-0012).

**Chain hash.** A block's name computed from its own tokens and the name of the block before it, so equal names mean equal whole prefixes.

**State snapshot.** A copy of every DeltaNet layer's state taken after exactly N tokens; what a hybrid model needs (besides KV blocks) to start a request at position N on a prefix-cache hit.

**Token budget (`max_num_batched_tokens`).** The most tokens one engine step may process. Decode rows always run; prefill pieces fill what is left.

**ITL (inter-token latency).** The gap between two consecutive streamed tokens of one reply. Its p99 shows the worst stalls a user sees, for example while another request's prompt is processed.

**Admission policy.** The rule that picks which waiting request starts next when the server is
behind (M5c): FCFS (arrival order), shortest prompt first, or tenant-fair. It never reorders
requests that are already running.

**Aging.** Raising a waiting request's priority the longer it waits, so a rule that prefers some
requests (e.g. short prompts) can't make others wait forever (starvation).

**Tenant.** A client of a shared server, e.g. one customer or one app. Ember takes it from the
OpenAI `user` field.

**Virtual token counter.** Fair scheduling bookkeeping: a per-tenant count of the tokens the
server has processed for it. The next request comes from the tenant with the smallest count.

**Preemption (swap).** Instead of dropping a preempted sequence's KV and state, copy them to CPU
memory and back when it resumes, so nothing is recomputed (M5d; Ember's default since E-26).
