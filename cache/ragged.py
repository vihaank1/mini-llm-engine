from dataclasses import dataclass
import torch
from torch.nn.functional import scaled_dot_product_attention


@dataclass
class RaggedKV:
    layers: list
    lengths: torch.Tensor
    capacity: int

    def replace_row(self, row, source):
        if not 0 <= row < self.lengths.numel() or not 0 <= source.length <= self.capacity:
            raise ValueError("Invalid row or cache length")
        for dst, src in zip(self.layers, source.layers, strict=True):
            for pair, prefix in zip(dst, src, strict=True):
                for out, data in zip(pair, prefix, strict=True):
                    out[row, :source.length].copy_(data[0, :source.length])
        self.lengths[row] = source.length


def allocate(layers, rows, capacity):
    buffers = [[tuple(t.new_zeros(rows, capacity, t.size(-1)) for t in pair)
                for pair in layer] for layer in layers]
    lengths = torch.zeros(rows, dtype=torch.long, device=layers[0][0][0].device)
    return RaggedKV(buffers, lengths, capacity)


def pack_caches(singles):
    if not singles or any(s.lengths.numel() != 1 for s in singles):
        raise ValueError("Expected single-row caches")
    result = allocate(singles[0].layers, len(singles), max(s.capacity for s in singles))
    for row, source in enumerate(singles):
        result.replace_row(row, source)
    return result


@torch.inference_mode()
def decode_ragged(model, tokens, cache):
    pos = cache.lengths
    if tokens.shape != (pos.numel(), 1) or pos.max().item() >= min(cache.capacity, model.block_size):
        raise ValueError("Expected one fitting token per row")
    rows = torch.arange(len(pos), device=pos.device)
    end = int(pos.max()) + 1
    mask = torch.arange(end, device=pos.device)[None, None, :] <= pos[:, None, None]
    x = model.token_embedding(tokens) + model.position_embedding(pos)[:, None]
    for block, layer in zip(model.blocks, cache.layers, strict=True):
        z = block.norm1(x)
        outputs = []
        for head, (k, v) in zip(block.attention.heads, layer, strict=True):
            k[rows, pos] = head.key(z)[:, 0]
            v[rows, pos] = head.value(z)[:, 0]
            outputs.append(scaled_dot_product_attention(head.query(z), k[:, :end], v[:, :end], attn_mask=mask))
        x = x + block.dropout(block.attention.projection(torch.cat(outputs, dim=-1)))
        x = x + block.dropout(block.feed_forward(block.norm2(x)))
    pos.add_(1)
    return model.output_layer(model.final_norm(x)), cache
