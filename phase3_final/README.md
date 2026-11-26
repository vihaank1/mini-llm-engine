# Phase 3 completion checks

Run modules from the project root on CPU with Python 3.12 and PyTorch. The measured environment was Linux x86_64, Python 3.12.14 and PyTorch 2.15.0+cpu. TinyGPT uses seeded synthetic prompts and weights. All benchmark timings include sampling. Raw results are in results/phase3-cpu.txt and results/phase3-checks.txt.

## Reproduce the last two inference experiments

    python -m phase3_final.check
    python -m phase3_final.bench

INT8 stores one scale per output channel, retains FP32 biases, embeddings and normalization, and reconstructs each linear weight for FP32 matmul. The storage count includes scales and buffers. The logit error and top-1 agreement use the same 50 prompt positions. Generation tests compare the cached quantized model with its own full-prefix reference.

Greedy speculative verification evaluates the pending target input and draft proposals in a single causally masked target block. A mismatch emits the target correction and truncates the target cache to the accepted prefix. With full acceptance and remaining budget, the last verification logit supplies a bonus token. The final budget caps all appends. The draft runs independently on the committed prefix using full-prefix forward calls. Both models must use the same token IDs. Tests cover first and partial rejection, full acceptance, bonus tokens, zero budget and context boundary, plus block logits against full forward.

The standalone benchmark compares four requests with 12 outputs each, on CPU with one thread, two warmups and eight measured repeats in rotating order. It times draft work, verification, cache updates, sampling and rollback. The independent random draft had zero acceptance in this sample. The measured result supports a slowdown for this configuration. It does not establish performance for trained models.

## Integrated scheduler measurements

Run `python -m benchmarks.phase3_schedulers paged` for batched arrivals and `python -m phase3_final.schedulers` for the replay including staggered arrivals. The latter records median per-request time to first token, inter-token gap and completion time from submission. It includes queueing and excludes scheduler construction. See the [project README](../README.md) and [raw scheduler results](../results/scheduler-latency.txt).
