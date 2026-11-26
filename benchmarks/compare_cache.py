from statistics import median
from time import perf_counter

import torch

from cache.model_decode import prefill, decode
from model.tiny_gpt import TinyGPT

@torch.inference_mode()
def run(model, prompt, cached, n=8):
    ids=prompt
    start=perf_counter()

    for i in range(n):
        if not cached:
            scores=model(ids)[:, -1:]
        elif i == 0:
            scores, layers = prefill(model, ids)
        else:
            scores, layers = decode(model, token, layers)
        
        token=scores[:, -1].argmax(dim=-1, keepdim=True)
        ids=torch.cat([ids, token], dim=1)
        
        if i == 0:
            first=perf_counter()

    end=perf_counter()
    return ids, (
        1000 * (first-start),
        1000 * (end-first) / (n-1),
        n / (end-start)
    )

if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = TinyGPT(12, 32).eval()
    prompt = torch.arange(16).remainder(12).reshape(1, -1)
    rows = {False: [], True: []}

    for i in range(25):
        outputs = []
        for cached in ((False, True) if i % 2 == 0 else (True, False)):
            ids, row = run(model, prompt, cached)
            outputs.append(ids)
            if i >= 5:
                rows[cached].append(row)
        assert torch.equal(*outputs)

    for cached, data in rows.items():
        first, later, rate = map(median, zip(*data))
        print(f"cached={cached}: first {first:.3f} ms, "
              f"later {later:.3f} ms, {rate:.0f} tok/s")