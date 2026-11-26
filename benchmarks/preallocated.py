from statistics import median, quantiles
from time import perf_counter

import torch

from cache.model_decode import prefill, decode
from cache.preallocated import (
    prefill_preallocated,
    decode_preallocated,
)
from model.tiny_gpt import TinyGPT

@torch.inference_mode()
def run(model, ids, continuation, fixed):
    start=perf_counter()

    if fixed:
        _, cache=prefill_preallocated(
            model,
            ids,
            ids.size(1) + continuation.size(1),
        )
    else:
        _, cache = prefill(model, ids)

    prefill_seconds=perf_counter()-start

    prefix_bytes=cache.nbytes if fixed else sum(
        t.numel() * t.element_size()
        for layer in cache
        for pair in layer
        for t in pair
    )
    
    decode_fn=decode_preallocated if fixed else decode

    start=perf_counter()
    for step in range(continuation.size(1)):
        scores, cache = decode_fn(
            model,
            continuation[:, step:step + 1],
            cache,
        )
    decode_seconds=perf_counter()-start

    return (
        prefill_seconds,
        decode_seconds,
        prefix_bytes,
        scores,
    )

def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)

    model= TinyGPT(
        12,
        256,
        embedding_size=64,
        num_heads=4,
        num_layers=2,
    ).cpu().eval()

    steps=32

    print(
        f"CPU FP32 | torch={torch.__version__} | threads=1 "
        "| warmup=3 | repeats=15"
    )

    for batch in (1,4):
        for prompt_length in (16,64,128):
            ids=torch.randint(
                0,12,(batch, prompt_length)
            )
            continuation=torch.randint(
                0,12,(batch,steps)
            )
            samples={False: [], True: []}

            for repeat in range(18):
                results={}
                order=(
                    (False, True)
                    if repeat % 2 == 0
                    else (True, False)
                )

                for fixed in order:
                    results[fixed]=run(
                        model,ids,continuation,fixed
                    )
                    if repeat >= 3:
                        samples[fixed].append(
                            results[fixed][:3]
                        )

                # Outside the timed regions
                torch.testing.assert_close(
                    results[False][3],
                    results[True][3],
                    rtol=1e-5,
                    atol=1e-6,
                )

            print(
                f"\nB={batch}, prompt={prompt_length},"
                f"decode_steps={steps}"
            )

            for fixed in (False, True):
                records=samples[fixed]
                times = [r[1] for r in records]
                q1,_,q3=quantiles(times,n=4)

                print(
                    f"fixed={fixed}: "
                    f"prefill={1000 * median(r[0] for r in records):.3f} ms,"
                    f"decode={1000 * median(times):.3f} ms,"
                    f"IQR=[{1000 * q1:.3f}, {1000 * q3:.3f}] ms,"
                    f"KV after prefill={records[0][2] / 1024:.1} KiB"
                )

            speedup=(
                median(r[1] for r in samples[False])
                / median(r[1] for r in samples[True])
            )
            print(f"Decode speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()

                


