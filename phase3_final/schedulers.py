"""End-to-end CPU evaluation for the outer Day 16 checkout."""
from statistics import median
from time import perf_counter
import torch
from .check import naive


def workload(kind):
    specs = []
    for i in range(24):
        if kind == "aligned":
            ids, n = [(i+j) % 32 for j in range(8)], 6
        elif kind in ("mixed", "staggered"):
            length = (3, 6, 9, 13)[i % 4]
            ids, n = [(i+j) % 32 for j in range(length)], (1,4,7,3)[i % 4]
        elif kind == "shared":
            ids, n = list(range(8)) + [8+i], 4
        else:
            raise ValueError(kind)
        specs.append((i // 2 if kind == "staggered" else 0, ids, n))
    assert len(specs) == 24
    assert sum(n for _, _, n in specs) == {"aligned":144, "mixed":90, "staggered":90, "shared":96}[kind]
    return specs


@torch.inference_mode()
def replay(factory, engine, specs, expected):
    from engine.request import Request
    scheduler = factory(engine)
    requests = [Request(torch.tensor([ids]), n) for _,ids,n in specs]
    indices = {id(r): i for i,r in enumerate(requests)}
    arrival, stamps = {}, [[] for _ in requests]
    cursor = tick = 0
    start = perf_counter()
    while cursor < len(requests) or scheduler.active or scheduler.waiting:
        if tick > 200:
            raise AssertionError("scheduler failed to drain")
        now = perf_counter()
        while cursor < len(specs) and specs[cursor][0] == tick:
            arrival[cursor] = now
            scheduler.submit(requests[cursor])
            cursor += 1
        events = scheduler.tick()
        now = perf_counter()
        for r, value in events:
            i = indices[id(r)]
            stamps[i].append((now, value))
        tick += 1
    wall = perf_counter() - start
    first, gaps, completion = [], [], []
    for i, events in enumerate(stamps):
        assert [v for _,v in events] == requests[i].generated == expected[i]
        first.append(events[0][0] - arrival[i])
        completion.append(events[-1][0] - arrival[i])
        gaps.extend(b[0]-a[0] for a,b in zip(events,events[1:]))
    pool = getattr(scheduler, "pool", None)
    return (wall, median(first), median(gaps), median(completion),
            getattr(scheduler, "reused_tokens", 0),
            (pool.reserved_bytes, pool.peak_used) if pool else None)


def main():
    from engine.engine import LLMEngine
    from engine.batched_scheduler import BatchedScheduler
    from engine.slot_scheduler import SlotScheduler
    from engine.paged_scheduler import PagedScheduler
    from model.runner import ModelRunner
    from model.tiny_gpt import TinyGPT
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = TinyGPT(32,32).cpu().eval()
    engine = LLMEngine(ModelRunner(model))
    factories = {"grouped": lambda e: BatchedScheduler(e, capacity=4),
                 "slots": lambda e: SlotScheduler(e, capacity=4),
                 "pages": lambda e: PagedScheduler(e, capacity=4),
                 "prefix": lambda e: PagedScheduler(e, capacity=4, prefix_entries=8)}
    for kind in ("aligned", "mixed", "staggered", "shared"):
        specs = workload(kind)
        with torch.inference_mode():
            expected = [naive(model, torch.tensor([p]), n)[0,-n:].tolist() for _,p,n in specs]
        samples = {name: [] for name in factories}
        for rep in range(8):
            names = list(factories)
            for name in names[rep % 4:] + names[:rep % 4]:
                row = replay(factories[name], engine, specs, expected)
                if kind == "shared" and name == "prefix":
                    assert row[4] == 184, row
                if rep >= 2:
                    samples[name].append(row)
        count = sum(map(len, expected))
        print(kind, "requests=24", f"outputs={count}")
        for name, rows in samples.items():
            wall, first, gap, end = [median(row[i] for row in rows) for i in range(4)]
            print(f"{name}: {count/wall:.0f} tok/s, wall={wall*1000:.3f} ms, "
                  f"TTFT={first*1000:.3f} ms, ITL={gap*1000:.3f} ms, "
                  f"request={end*1000:.3f} ms, hits={rows[-1][4]}, "
                  f"pool(bytes,peak pages)={rows[-1][5]}")


if __name__ == "__main__":
    main()
