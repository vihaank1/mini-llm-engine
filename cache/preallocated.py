import torch
from .model_decode import prefill
from .ragged import RaggedKV, allocate, decode_ragged


class KVBuffer(RaggedKV):
    @property
    def length(self):
        return int(self.lengths[0])

    @property
    def nbytes(self):
        return sum(t.nbytes for layer in self.layers for pair in layer for t in pair)


@torch.inference_mode()
def prefill_preallocated(model, ids, capacity):
    length = ids.size(1)
    if not length <= capacity <= model.block_size:
        raise ValueError("Prompt must fit within cache and model capacity")
    scores, prefix = prefill(model, ids)
    base = allocate(prefix, ids.size(0), capacity)
    cache = KVBuffer(base.layers, base.lengths, capacity)
    for layer, source in zip(cache.layers, prefix, strict=True):
        for pair, src in zip(layer, source, strict=True):
            for out, data in zip(pair, src, strict=True):
                out[:, :length].copy_(data)
    cache.lengths.fill_(length)
    return scores, cache


decode_preallocated = decode_ragged
