import torch

from generate import generate
from model import TinyGPT


def main():
    torch.manual_seed(42)
    model = TinyGPT(vocab_size=12, block_size=16).eval()
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]])
    ids = prompt.clone()
    positions = 0
    with torch.inference_mode():
        for _ in range(3):
            length = ids.shape[1]
            logits = model(ids)
            last_scores = logits[:, -1, :]
            next_id = last_scores.argmax(dim=-1, keepdim=True)
            print(f"input length {length} -> token {next_id.item()}")
            positions += length
            ids = torch.cat([ids, next_id], dim=1)

    reference = generate(model, prompt, max_new_tokens=3, top_k=1)
    assert ids.shape == (1, 9) and torch.equal(ids, reference)
    print(f"PASS: matched reference; processed {positions} positions")


if __name__ == "__main__":
    main()
