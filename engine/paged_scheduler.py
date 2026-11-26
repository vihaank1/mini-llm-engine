from collections import OrderedDict

import torch

from cache.model_decode import prefill
from cache.paged_decode import PageState, append_token
from cache.pages import PagePool
from engine.request import Status
from engine.slot_scheduler import SlotScheduler


class PagedScheduler(SlotScheduler):
    def __init__(self, engine, capacity=2, page_size=4, prefix_entries=0):
        super().__init__(engine, capacity)
        model = engine.runner.model
        if prefix_entries < 0 or page_size < 1:
            raise ValueError("Invalid prefix or page capacity")

        # Provision for full active contexts plus retained prefix entries
        # Later, a tighter pool can use admission control and eviction
        pages_per_context = (model.block_size + page_size - 1) // page_size
        num_pages = (capacity + prefix_entries) * pages_per_context
        self.pool = PagePool(model, num_pages, page_size)
        self.states = {}
        self.prefixes = OrderedDict()
        self.prefix_entries = prefix_entries
        self.reused_tokens = 0

    def _remember(self, key, state, scores):
        if not key or not self.prefix_entries or key in self.prefixes:
            return

        if len(self.prefixes) == self.prefix_entries:
            _, (old_pages, _) = self.prefixes.popitem(last=False)
            self.pool.release(old_pages)

        count = len(key) // self.pool.page_size
        pages = tuple(state.table[:count])
        boundary_scores = scores.clone()
        self.pool.retain(pages)
        self.prefixes[key] = (pages, boundary_scores)

    def _load_prompt(self, request, row):
        model = self.engine.runner.model
        ids = request.prompt
        length = ids.size(1)
        boundary = length - length % self.pool.page_size
        key = (
            tuple(ids[0, :boundary].tolist())
            if self.prefix_entries and boundary else ()
        )
        hit = self.prefixes.get(key)
        state = PageState([], 0)

        try:
            if hit is not None:
                pages, scores = hit
                self.pool.retain(pages)
                state = PageState(list(pages), boundary)
                self.prefixes.move_to_end(key)
                self.reused_tokens += boundary
            else:
                # A cacheable miss needs logits at the page boundary
                initial = boundary if key else length
                scores, prefix = prefill(model, ids[:, :initial])
                state.table = self.pool.allocate(self.pool.required(initial))
                self.pool.load_prefix(state.table, prefix, initial)
                state.length = initial
                self._remember(key, state, scores)

            for pos in range(state.length, length):
                scores = append_token(
                    model, self.pool, state, ids[:, pos:pos + 1]
                )
        except Exception:
            self.pool.release(state.table)
            raise

        self.states[id(request)] = state
        return scores[0, -1].argmax().item()

    def _decode_rows(self, rows, emitted):
        model = self.engine.runner.model
        for row in rows:
            request = self.owners[row]
            token = request.prompt.new_tensor([[request.generated[-1]]])
            scores = append_token(
                model, self.pool, self.states[id(request)], token
            )
            emitted[id(request)] = scores[0, -1].argmax().item()

    @torch.inference_mode()
    def tick(self):
        events = super().tick()
        for request, _ in events:
            if request.status == Status.FINISHED:
                state = self.states.pop(id(request))
                self.pool.release(state.table)
        return events

    def clear_prefixes(self):
        for pages, _ in self.prefixes.values():
            self.pool.release(pages)
        self.prefixes.clear()