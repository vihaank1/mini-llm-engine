from collections import Counter


class PagePool:
    """Fixed-size physical K/V pages, shared only at full-page boundaries."""

    def __init__(self, model, num_pages, page_size):
        if min(num_pages, page_size) <= 0:
            raise ValueError("Page count and page size must be positive")
        self.page_size = page_size
        self.layers = [
            [tuple(proj.weight.new_zeros(num_pages, page_size, head.head_size)
                   for proj in (head.key, head.value)) for head in block.attention.heads]
            for block in model.blocks
        ]
        self.refs = [0] * num_pages
        self.free = list(reversed(range(num_pages)))
        self.peak_used = 0

    @property
    def reserved_bytes(self):
        return sum(t.nbytes for layer in self.layers for pair in layer for t in pair)

    def required(self, tokens):
        return (tokens + self.page_size - 1) // self.page_size

    def allocate(self, count):
        if count < 0 or count > len(self.free):
            raise ValueError("Insufficient free KV pages")
        result = [self.free.pop() for _ in range(count)]
        for page in result:
            self.refs[page] = 1
        self.peak_used = max(self.peak_used, len(self.refs) - len(self.free))
        return result

    def retain(self, pages):
        if any(p < 0 or p >= len(self.refs) or not self.refs[p] for p in pages):
            raise ValueError("Cannot retain a free or invalid page")
        for page in pages:
            self.refs[page] += 1

    def release(self, pages):
        counts = Counter(pages)
        if any(p < 0 or p >= len(self.refs) or n > self.refs[p] for p, n in counts.items()):
            raise ValueError("Invalid page release")
        for p, n in counts.items():
            self.refs[p] -= n
            if self.refs[p] == 0:
                self.free.append(p)

    def load_prefix(self, table, prefix, length):
        for logical, page in enumerate(table):
            start = logical * self.page_size
            stop = min(start + self.page_size, length)
            for layer, source in zip(self.layers, prefix, strict=True):
                for pair, src in zip(layer, source, strict=True):
                    for out, data in zip(pair, src, strict=True):
                        out[page, :stop-start].copy_(data[0, start:stop])
