import torch
from torch.nn import functional as F


@torch.inference_mode()
def verify_block(model, ids, cache):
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
