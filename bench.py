import statistics
import time

import torch

from generate import generate
from model import TinyGPT
from runtime import generate_naive


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = TinyGPT(vocab_size=12, block_size=32).eval()
    prompt = torch.arange(16).remainder(12).unsqueeze(0)
    count = 8
    expected = generate(model, prompt, count, top_k=1)
    assert torch.equal(generate_naive(model, prompt, count), expected)
    for _ in range(5):
        generate_naive(model, prompt, count)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        generate_naive(model, prompt, count)
        times.append(time.perf_counter() - start)
    seconds = statistics.median(times)
    print(f"CPU | PyTorch {torch.__version__} | {next(model.parameters()).dtype} | 1 thread")
    print(f"P=16 N=8 | median {seconds * 1000:.3f} ms | {count / seconds:.1f} output tokens/s")


if __name__ == "__main__":
    main()
