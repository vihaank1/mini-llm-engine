import argparse
from statistics import median, quantiles
from time import perf_counter

import torch

from engine.speculative import greedy, speculate
from model.tiny_gpt import TinyGPT

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cached', action='store_true')
    cached=parser.parse_args().cached

    torch.set_num_threads(1)
    torch.manual_seed(42)

    target=TinyGPT(
        32,48, embedding_size=32, num_heads=4, num_layers=2
    ).eval()
    draft=TinyGPT(
        32,48, embedding_size=16, num_heads=2, num_layers=1
    ).eval()

    prompts=[torch.randint(32, (1,p)) for p in (2,8,16,24)]
    n=12
    expected=[greedy(target, p, n) for p in prompts]
    times={False: [], True: []}

    for rep in range(10):
        order=(False, True) if rep % 2 == 0 else (True, False)

        for spec in order:
            outputs, rounds = [], []
            start=perf_counter()

            for prompt in prompts:
                if spec:
                    ids,log=speculate(
                        target, draft, prompt, n, cached=cached
                    )
                    rounds.extend(log)
                else:
                    ids=greedy(target, prompt, n, cached=cached)
                outputs.append(ids)

            elapsed=perf_counter()-start

            assert all(
                torch.equal(actual, reference)
                for actual, reference in zip(outputs, expected, strict=True)
            )

            if rep >= 2:
                times[spec].append(elapsed)
                
            if spec:
                counters = (
                    len(rounds),
                    sum(k for k, accepted in rounds),
                    sum(accepted for k, accepted in rounds),
                )

    total = n * len(prompts)
    print(
        f"CPU | torch={torch.__version__} | threads=1 "
        f"| cached={cached} | outputs={total}"
    )

    for spec, values in times.items():
        seconds = median(values)
        q1, _, q3 = quantiles(values, n=4)
        print(
            f"spec={spec}: {seconds * 1000:.2f} ms, "
            f"IQR [{1000 * q1:.2f}, {1000 * q3:.2f}], "
            f"{total / seconds:.0f} output tok/s"
        )

    calls, proposed, accepted = counters
    print(
        f"target calls {total} -> {calls}; "
        f"draft calls={proposed}; accepted={accepted}/{proposed}"
    )


if __name__ == "__main__":
    main()