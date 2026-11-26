import unittest
import torch
from benchmarks.phase3_schedulers import workload
from engine.engine import LLMEngine
from engine.paged_scheduler import PagedScheduler
from engine.slot_scheduler import SlotScheduler
from engine.request import Request
from engine.speculative import greedy
from model.runner import ModelRunner
from model import TinyGPT


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = TinyGPT(32, 32).eval()
        self.engine = LLMEngine(ModelRunner(self.model))

    def test_physical_rows(self):
        for cls in (SlotScheduler, PagedScheduler):
            scheduler = cls(self.engine, capacity=2)
            a, b, c = [Request(torch.tensor([ids]), n) for ids, n in
                       [([1, 2, 3], 1), ([4, 5], 4), ([6], 2)]]
            scheduler.submit(a)
            scheduler.submit(b)
            trace, rows = [], []
            for tick in range(4):
                if tick == 1:
                    scheduler.submit(c)
                trace.append([id(r) for r, _ in scheduler.tick()])
                rows.append(dict(scheduler.last_rows))
            self.assertEqual(trace, [[id(r) for r in stream] for stream in
                                     [(a,b), (b,c), (b,c), (b,)]])
            self.assertEqual(rows[0][id(a)], rows[1][id(c)])
            self.assertEqual(len({m[id(b)] for m in rows}), 1)
            for request in (a,b,c):
                expected = greedy(self.model, request.prompt, request.max_new_tokens)
                self.assertEqual(request.generated, expected[0, request.prompt.size(1):].tolist())

    def test_shared_workload(self):
        scheduler = PagedScheduler(self.engine, capacity=4, page_size=4, prefix_entries=1)
        specs = workload('shared')
        self.assertEqual(len(specs), 24)
        for ids, budget in specs:
            scheduler.submit(Request(torch.tensor([ids]), budget))
        while scheduler.waiting or scheduler.active:
            scheduler.tick()
        self.assertEqual(len(scheduler.finished), 24)
        self.assertEqual(scheduler.reused_tokens, 184)
        for req in scheduler.finished:
            self.assertEqual(req.generated, greedy(self.model, req.prompt, 4)[0,-4:].tolist())
        scheduler.clear_prefixes()
        self.assertFalse(any(scheduler.pool.refs))

    def test_exhaustion_and_release(self):
        from cache.pages import PagePool
        pool = PagePool(self.model, num_pages=3, page_size=4)
        pages = pool.allocate(3)
        pool.retain([pages[1]])
        pool.release([pages[2], pages[0]])
        with self.assertRaises(ValueError):
            pool.allocate(3)
        fragmented = pool.allocate(2)
        self.assertEqual(fragmented, [pages[0], pages[2]])
        pool.release(fragmented)
        pool.release([pages[1]])
        self.assertEqual(pool.refs[pages[1]], 1)
        pool.release([pages[1]])
        self.assertEqual(len(pool.free), 3)

    def test_exact_hit_and_eviction(self):
        s = PagedScheduler(self.engine, capacity=1, page_size=4, prefix_entries=1)
        for prefix, expected_hits in [([1,2,3,4], 0), ([1,2,3,4], 4),
                                      ([4,3,2,1], 4), ([1,2,3,4], 4)]:
            req = Request(torch.tensor([prefix]), 3)
            s.submit(req)
            while s.waiting or s.active:
                s.tick()
            self.assertEqual(s.reused_tokens, expected_hits)
            self.assertEqual(req.generated, greedy(self.model, req.prompt, 3)[0,-3:].tolist())
        s.clear_prefixes()
        self.assertEqual(len(s.pool.free), len(s.pool.refs))
