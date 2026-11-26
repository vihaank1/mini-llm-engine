from statistics import median, quantiles
from time import perf_counter

import torch

from cache.preallocated import (
    prefill_preallocated,
    decode_preallocated
)
from cache.ragged import pack_caches, decode_ragged
from model.tiny_gpt import TinyGPT

@torch.inference_mode()
def run(model, prompts, continuation, ragged):
    steps=continuation.size(1)
    capacity=max(p.size(1) for p in prompts)+steps

    if ragged:
        singles=[
            prefill_preallocated(model, p, capacity)[1]
            for p in prompts
        ]
        cache=pack_caches(singles)
        calls=steps

    else:
        buckets={}
        for row, prompt in enumerate(prompts):
            buckets.setdefault(
                prompt.size(1), []
            ).append(row)

        groups=[]
        for rows in buckets.values():
            ids=torch.cat(
                [prompts[row] for row in rows], dim=0
            )
            _, group_cache = prefill_preallocated(
                model, ids, capacity
            )
            groups.append((torch.tensor(rows), group_cache))

        calls=steps*len(groups)

    scores=model.output_layer.weight.new_empty(
        (len(prompts), 1, model.output_layer.out_features)
    )

    # Time decode only: prefill and packing are above
    start=perf_counter()
    
    for step in range(steps):
        tokens=continuation[:, step:step+1]

        if ragged:
            scores,cache=decode_ragged(
                model,tokens,cache
            )
        else:
            for rows, group_cache in groups:
                output,_=decode_preallocated(
                    model, tokens[rows], group_cache
                )
                scores[rows]=output
    
    seconds=perf_counter()-start
    return seconds, scores, calls

def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)

    model=TinyGPT(
        12,128,
        embedding_size=48,
        num_heads=4,
        num_layers=2,
    ).cpu().eval()

    print(
        f"CPU | torch={torch.__version__} | threads=1"
        "| warmup=3 | repeats=15"
    )

    cases=(
        [16,16,16,16],
        [4,8,16,32],
        [1,1,1,64],
    )

    for lengths in cases:
        prompts=[
            torch.randint(0,12,(1,n))
            for n in lengths
        ]
        continuation=torch.randint(
            0,12,(len(lengths), 16)
        )
        samples={False: [], True: []}

        for repeat in range(18):
            results={}
            order=(
                (False, True)
                if repeat % 2 == 0
                else (True, False)
            )

            for ragged in order:
                results[ragged]=run(
                    model,prompts,continuation, ragged
                )
                if repeat >= 3:
                    samples[ragged].append(
                        results[ragged][0]
                    )

            torch.testing.assert_close(
                results[False][1],
                results[True][1],
                rtol=1e-5,
                atol=1e-6,
            )

        print(
            f"\nPrompt lengths={lengths}; 16 decode steps"
        )

        for ragged in (False, True):
            times=samples[ragged]
            q1,_,q3=quantiles(times,n=4)
            label='ragged' if ragged else 'grouped'

            print(
                f'{label}: {1000*median(times):.3f} ms,'
                f"IQR=[{1000 * q1:.3f}, {1000 * q3:.3f}] ms, "
                f"calls={results[ragged][2]}"
            )

        speedup = (
            median(samples[False])
            / median(samples[True])
        )
        print(f"Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()