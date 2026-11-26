from dataclasses import dataclass

import torch
from torch.nn.functional import scaled_dot_product_attention


@dataclass
class PageState:
    table: list
    length: int


@torch.inference_mode()
def append_token(model, pool, state, token):
    pos = state.length
    if token.shape != (1, 1) or pos >= model.block_size:
        raise ValueError("Expected one token within the context window")
    index, offset = divmod(pos, pool.page_size)
    fresh = pool.allocate(1) if index == len(state.table) else []
    table = state.table + fresh
    destination = table[index]
    try:
        if pool.refs[destination] != 1:
            raise ValueError("Appending requires a private tail page")
        x = model.token_embedding(token) + model.position_embedding(token.new_tensor([pos]))
        physical = token.new_tensor(table)
        for block, layer in zip(model.blocks, pool.layers, strict=True):
            z = block.norm1(x)
            outputs = []
            for head, (k, v) in zip(block.attention.heads, layer, strict=True):
                k[destination, offset].copy_(head.key(z)[0, 0])
                v[destination, offset].copy_(head.value(z)[0, 0])
                # Gather pages in logical order for the reference attention kernel.
                keys = k.index_select(0, physical).flatten(0, 1)[:pos+1]
                values = v.index_select(0, physical).flatten(0, 1)[:pos+1]
                outputs.append(scaled_dot_product_attention(head.query(z), keys[None], values[None]))
            x = x + block.dropout(block.attention.projection(torch.cat(outputs, dim=-1)))
            x = x + block.dropout(block.feed_forward(block.norm2(x)))
        scores = model.output_layer(model.final_norm(x))
    except Exception:
        pool.release(fresh)
        raise
    state.table.extend(fresh)
    state.length += 1
    return scores
