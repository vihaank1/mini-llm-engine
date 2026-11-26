# Mini LLM inference engine

A CPU PyTorch implementation of greedy autoregressive inference with TinyGPT. The model lives in `model/`. Request state and scheduling live in `engine/`. The runtime compares each optimization against full-prefix generation with fixed weights and prompts.

## Reproduce

Use Python 3.12 and PyTorch. These measurements used Linux x86-64, Python 3.12.14 and PyTorch 2.15.0+cpu. From the repository root:

```sh
python -m pip install torch
python trace.py
python -m unittest -v test_runtime phase3_final.check test_speculative_rounds test_scheduler
python -m benchmarks.phase3_schedulers paged
python -m phase3_final.schedulers
python -m phase3_final.bench
```

For individual comparisons run `python -m benchmarks.compare_cache`, `python -m benchmarks.static_batch`, `python -m benchmarks.preallocated`, `python -m benchmarks.ragged` or `python -m benchmarks.speculative --cached`. Omit `--cached` for full-prefix speculative verification.

## How the runtime works

- **Prefill and decode.** Prefill reads a prompt of shape [batch, time] and returns the final position's scores [batch, 1, vocabulary]. Each attention head saves keys and values [batch, time, head width]. Decode appends one position. Each new query still reads its preceding keys and values.
- **Batching.** Grouping same-length requests combines model calls. Fixed slots hold a physical row until the request finishes. Ragged decode uses a length and mask for each row. The two-slot test admits C into A's old row while B continues generating.
- **Paging and reuse.** A logical page table maps a request's positions into fixed-size physical pages. Full-page prompt prefixes can share references. Appends use a private tail. The CPU attention implementation gathers pages into logical order. This adds copying and makes paging a poor throughput choice on some small workloads.
- **INT8 storage.** Per-output-channel scales compress linear weights. The reference implementation reconstructs FP32 weights for each forward pass. The benchmark prints stored bytes, logit error and top-1 agreement.
- **Speculation.** A draft proposes tokens sequentially. The target checks a block, emits the accepted prefix and supplies a correction or bonus token when budget remains. Rejected positions are removed from the target's logical KV history. Tests force a mismatch at each of the first three positions and check exact token equivalence.

## Measurements

The shared workload submits 24 requests with the same first eight tokens and a private suffix, generating four tokens each. The first request populates the cache. The next 23 reuse 184 prompt tokens in total. A misplaced return previously stopped workload construction after one request. The benchmark now checks workload size, generated tokens and reuse on every repeat.

| Single-thread CPU workload | Observed outcome |
| --- | --- |
| Two requests, static batching | 3,522 output tokens/s serial and 6,863 batched |
| Shared prompts, paging | 3,122 output tokens/s with paging and 3,296 with prefix reuse in the scheduler benchmark |
| Mixed prompt lengths 4, 8, 16, 32 | Grouped decode used 64 calls. Ragged decode used 16 and took 10.07 ms versus 35.05 ms |
| Independent random draft, cached target | Zero of 132 proposals accepted. Both paths used 48 target calls |

Time to first token includes waiting in the queue. Inter-token latency measures the gap between emitted tokens. Throughput counts generated tokens only. Use the raw measurements to compare runs with the same workload and timing boundaries. [Scheduler timing](results/schedulers.txt) · [Latency and page occupancy](results/scheduler-latency.txt) · [INT8 and speculation](results/integrated-quant-spec.txt) · [All results](results/)

## Implementation and verification

The request, scheduler and benchmark sources were recovered from the project uploads. The speculative draft loop and benchmark defects were corrected. The original Mac cache package was unavailable. The published checkout integrates compatible dense, preallocated, ragged and paged cache support with the uploaded schedulers. Tests cover independent greedy equivalence, shared prefixes, exact hits, eviction, page exhaustion and release, physical row reuse, and speculative rollback. All published performance figures use seeded synthetic prompts and untrained models. [Test log](results/integration-checks.txt)
