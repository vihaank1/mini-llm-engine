import argparse
from statistics import median
from time import perf_counter

import torch

from engine.batched_scheduler import BatchedScheduler
from engine.speculative import greedy
from engine.engine import LLMEngine
from engine.request import Request
from engine.slot_scheduler import SlotScheduler
from model.runner import ModelRunner
from model.tiny_gpt import TinyGPT

def workload(kind):
    specs=[]
    for i in range(24):
        if kind=='aligned':
            ids=[(i+j) % 32 for j in range(8)]
            budget=6
        elif kind=='mixed':
            length=(3,6,9,13)[i % 4]
            ids = [(i + j) % 32 for j in range(length)]
            budget = (1, 4, 7, 3)[i % 4]
        else:
            # Eight shared tokens, followed by a private suffix
            ids=list(range(8)) + [8+i]
            budget=4
        specs.append((ids, budget))
    return specs


@torch.inference_mode()
def run(factory, model, specs):
    requests=[Request(torch.tensor([ids]),n) for ids, n in specs]
    scheduler=factory(LLMEngine(ModelRunner(model)))
    first={}
    start=perf_counter()

    # All requests arrive together. TTFT includes queueing
    for request in requests:
        scheduler.submit(request)

    while scheduler.waiting or scheduler.active:
        events=scheduler.tick()
        elapsed=perf_counter() - start
        for request, _ in events:
            first.setdefault(id(request), elapsed)
    
    total=perf_counter()-start
    outputs=[tuple(r.generated) for r in requests]
    assert all(len(out)==n for out, (_,n) in zip(outputs, specs))
    return (
        total,
        median(first.values()),
        outputs,
        getattr(scheduler, 'reused_tokens', 0),
    )


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode', choices=['dense', 'paged'])
    mode=parser.parse_args().mode

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model=TinyGPT(32,32).cpu().eval()
    factories={
        'grouped': lambda e: BatchedScheduler(e, capacity=4),
        'slots': lambda e: SlotScheduler(e, capacity=4),
    }
    if mode == 'paged':
        from engine.paged_scheduler import PagedScheduler

        factories.update({
            'pages': lambda e: PagedScheduler(e, capacity=4),
            'prefix': lambda e: PagedScheduler(e, capacity=4, prefix_entries=8),
        })

    for kind in ('aligned','mixed','shared'):
        specs=workload(kind)
        assert len(specs) == 24
        expected = [tuple(greedy(model, torch.tensor([ids]), n)[0, -n:].tolist())
                    for ids, n in specs]
        names=list(factories)
        samples={name: [] for name in names}

        for rep in range(12):
            # Rotate which implementation runs first
            offset=rep % len(names)
            for name in names[offset:] + names[:offset]:
                total, first, outputs, hits=run(
                    factories[name], model, specs
                )
                assert outputs==expected, (kind,name)
                if kind == 'shared' and name == 'prefix':
                    assert hits == 23 * 8, hits
                if rep >= 4:
                    samples[name].append((total, first, hits))

        print(f"\n{kind} | CPU | threads=1 | capacity=4")
        for name, records in samples.items():
            seconds = median(r[0] for r in records)
            first = median(r[1] for r in records)
            tokens = sum(n for _, n in specs)
            print(
                f"{name:8s} "
                f"total={1000 * seconds:.2f} ms  "
                f"median TTFT={1000 * first:.2f} ms  "
                f"{tokens / seconds:.0f} output tok/s  "
                f"reused prompt tokens={records[-1][2]}"
            )


if __name__ == "__main__":
    main()