import torch


@torch.inference_mode()
def generate_naive(model, prompt_ids, max_new_tokens):
    """Generate exactly N greedy tokens for one request on an eval-mode model."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty prompt shaped [1, P]")
    if max_new_tokens < 0 or prompt_ids.shape[1] + max_new_tokens > model.block_size:
        raise ValueError("Generation count must fit within the context window")

    ids = prompt_ids
    for _ in range(max_new_tokens):
        token = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)
    return ids
