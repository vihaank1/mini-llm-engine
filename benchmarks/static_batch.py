from statistics import median
from time import perf_counter

import torch

from cache.model_decode import prefill, decode
from model.tiny_gpt import TinyGPT


@torch.inference_mode()
def generate(model, ids, count, verify=False):
    scores, kv = prefill(model, ids)

    for step in range(count):
        if verify:
            # Compare each row against an independent uncached forward.
            reference = torch.cat([
                model(row.unsqueeze(0))[:, -1:]
                for row in ids
            ])
            torch.testing.assert_close(
                scores, reference, rtol=1e-5, atol=1e-6
            )

        token = scores[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)

        if step + 1 < count:
            scores, kv = decode(model, token, kv)

    return ids


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    model = TinyGPT(12, 32).eval()
    prompt = torch.arange(16).remainder(12)
    prompts = torch.stack((prompt, prompt.flip(0)))

    def serial():
        return torch.cat([
            generate(model, row.unsqueeze(0), 8)
            for row in prompts
        ])

    def batched():
        return generate(model, prompts, 8)

    expected = generate(model, prompts, 8, verify=True)
    assert torch.equal(serial(), expected)
    print("PASS: batched logits and generated tokens match references")

    timings = {"serial": [], "batched": []}
    paths = [("serial", serial), ("batched", batched)]

    for repeat in range(25):
        order = paths if repeat % 2 == 0 else list(reversed(paths))

        for name, function in order:
            start = perf_counter()
            result = function()
            elapsed = perf_counter() - start

            assert torch.equal(result, expected)
            if repeat >= 5:
                timings[name].append(elapsed)

    for name, samples in timings.items():
        seconds = median(samples)
        print(
            f"{name}: {seconds * 1000:.3f} ms for both requests, "
            f"{16 / seconds:.0f} output tok/s"
        )


if __name__ == "__main__":
    main()