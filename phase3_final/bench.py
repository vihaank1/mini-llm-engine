import platform
from statistics import median, quantiles
from time import perf_counter

import torch
from .models import TinyGPT
from .quant import quantize, model_bytes
from engine.speculative import greedy, speculate
from .check import naive


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    target = TinyGPT(32, 48, embedding_size=32, num_heads=4, num_layers=2).eval()
    draft = TinyGPT(32, 48, embedding_size=16, num_heads=2, num_layers=1).eval()
    compressed = quantize(target)
    prompts = [torch.randint(32, (1, n)) for n in (2, 8, 16, 24)]
    logits = torch.cat([target(p)[0] for p in prompts])
    approx = torch.cat([compressed(p)[0] for p in prompts])
    print(platform.system(), platform.machine(), platform.python_version(),
          torch.__version__, "CPU FP32, 1 thread, seed=42")
    print("Whole-model tensor bytes FP32/INT8:", model_bytes(target), model_bytes(compressed))
    print("Max logit error:", (logits-approx).abs().max().item(),
          "top-1 agreement:", (logits.argmax(-1)==approx.argmax(-1)).float().mean().item())
    outputs = [naive(target, p, 12) for p in prompts]
    quant_outputs = [naive(compressed, p, 12) for p in prompts]
    modes = {
        "full-prefix": lambda p: naive(target, p, 12),
        "cached": lambda p: greedy(target, p, 12, cached=True),
        "int8-cached": lambda p: greedy(compressed, p, 12, cached=True),
        "speculative": lambda p: speculate(target, draft, p, 12, cached=True),
    }
    times = {name: [] for name in modes}
    for rep in range(10):
        names = list(modes)
        for name in names[rep % 4:] + names[:rep % 4]:
            start = perf_counter()
            result = [modes[name](p) for p in prompts]
            seconds = perf_counter() - start
            if name == "speculative":
                rounds = [row for _, history in result for row in history]
                stats = dict(proposed=sum(k for k, _ in rounds),
                             accepted=sum(a for _, a in rounds), target_calls=len(rounds))
                result = [ids for ids, _ in result]
            reference = quant_outputs if name == "int8-cached" else outputs
            assert all(torch.equal(a,b) for a,b in zip(result, reference, strict=True))
            if rep >= 2:
                times[name].append(seconds)
    print("Four serial requests x 12 output tokens; 2 warmups, 8 measured repeats")
    for name, samples in times.items():
        q1, _, q3 = quantiles(samples, n=4)
        print(f"{name}: {1000*median(samples):.3f} ms, IQR [{1000*q1:.3f}, {1000*q3:.3f}], "
              f"{48/median(samples):.1f} output tok/s")
    print("Speculative counters:", stats, "cached baseline target calls:", 48)


if __name__ == "__main__":
    main()
