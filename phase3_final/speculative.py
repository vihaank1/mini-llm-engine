"""Single-request greedy verification with a rollback-capable target KV cache."""
import torch
from torch.nn import functional as F


def validate(model, ids, budget):
    if (model.training or ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long
            or type(budget) is not int or budget < 0
            or not 1 <= ids.size(1) <= model.block_size - budget):
        raise ValueError("Expected eval model, one nonempty int64 prompt and a fitting budget")


@torch.inference_mode()
def chunk(model, ids, cache):
    """Append a block of input tokens. Every query sees only its causal prefix."""
    start = 0 if cache is None else cache[0][0][0].size(1)
    pos = torch.arange(start, start + ids.size(1), device=ids.device)
    keys = torch.arange(start + ids.size(1), device=ids.device)
    mask = keys[None, :] <= pos[:, None]
    x = model.token_embedding(ids) + model.position_embedding(pos)
    updated = []
    for i, block in enumerate(model.blocks):
        z = block.norm1(x)
        heads, layer = [], []
        for j, head in enumerate(block.attention.heads):
            k, v = head.key(z), head.value(z)
            if cache is not None:
                old_k, old_v = cache[i][j]
                k = torch.cat((old_k, k), dim=1)
                v = torch.cat((old_v, v), dim=1)
            heads.append(F.scaled_dot_product_attention(head.query(z), k, v, attn_mask=mask))
            layer.append((k, v))
        x = x + block.dropout(block.attention.projection(torch.cat(heads, dim=-1)))
        x = x + block.dropout(block.feed_forward(block.norm2(x)))
        updated.append(layer)
    return model.output_layer(model.final_norm(x)), updated


@torch.inference_mode()
def cached_greedy(model, ids, budget):
    validate(model, ids, budget)
    pending, cache = ids, None
    for _ in range(budget):
        scores, cache = chunk(model, pending, cache)
        pending = scores[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, pending), dim=1)
    return ids


@torch.inference_mode()
def speculative(model, draft, ids, budget, width=3):
    validate(model, ids, budget)
    validate(draft, ids, budget)
    if type(width) is not int or width < 1:
        raise ValueError("width must be positive")
    stats = dict(proposed=0, accepted=0, target_calls=0, draft_calls=0)
    pending, cache = ids, None
    remaining = budget
    while remaining:
        draft_ids = ids
        count = min(width, remaining)
        for _ in range(count):
            token = draft(draft_ids)[:, -1].argmax(-1, keepdim=True)
            draft_ids = torch.cat((draft_ids, token), dim=1)
        proposals = draft_ids[:, -count:]
        scores, extended = chunk(model, torch.cat((pending, proposals), dim=1), cache)
        predictions = scores[:, pending.size(1)-1:].argmax(-1)
        mismatches = (proposals != predictions[:, :count]).nonzero()
        accepted = int(mismatches[0, 1]) if mismatches.numel() else count
        stats["proposed"] += count
        stats["accepted"] += accepted
        stats["target_calls"] += 1
        stats["draft_calls"] += count
        valid = ids.size(1) + accepted
        ids = torch.cat((ids, proposals[:, :accepted]), dim=1)
        remaining -= accepted
        if remaining:
            pending = predictions[:, accepted:accepted+1]
            ids = torch.cat((ids, pending), dim=1)
            remaining -= 1
        if remaining:
            cache = [[(k[:, :valid], v[:, :valid]) for k, v in layer] for layer in extended]
    return ids, stats
