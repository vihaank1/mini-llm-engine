from types import SimpleNamespace

import torch

from cache.model_decode import prefill
from cache.ragged import RaggedKV, decode_ragged
from engine.request import Status
from engine.scheduler import Scheduler


class SlotScheduler(Scheduler):
    def __init__(self, engine, capacity=2):
        super().__init__(engine, capacity)
        self.cache=None
        self.owners=[None] * capacity
        self.last_rows={}    # Request ID -> physical row serviced this tick

    def _load_prompt(self, request, row):
        model=self.engine.runner.model
        scores, prefix=prefill(model, request.prompt)
        length=request.prompt.size(1)

        if self.cache is None:
             # Allocate the physical rows once, using the model's K/V shapes
             layers=[
                 [
                     tuple(
                         t.new_zeros(
                             (self.capacity, model.block_size, t.size(2))
                         )
                         for t in pair
                     )
                     for pair in layer
                 ]
                 for layer in prefix
             ]
             lengths=request.prompt.new_zeros(self.capacity)
             self.cache=RaggedKV(layers,lengths,model.block_size)

        self.cache.replace_row(
            row, SimpleNamespace(layers=prefix,length=length)
        )
        return scores[0,-1].argmax().item()
    
    def _decode_rows(self, rows, emitted):
        # Adjacent physical rows can share a decode call. 
        # Basic slices are views, so writes update the original K/V and length tensors
        start=0
        while start<len(rows):
            end=start+1
            while end < len(rows) and rows[end] == rows[end-1] + 1:
                end+=1

            run=rows[start:end]
            span=slice(run[0], run[-1]+1)
            view=RaggedKV(
                [
                    [(k[span],v[span]) for k, v in layer]
                    for layer in self.cache.layers
                ],
                self.cache.lengths[span],
                self.cache.capacity,
            )
            requests=[self.owners[row] for row in run]
            tokens=requests[0].prompt.new_tensor(
                [[r.generated[-1]] for r in requests]
            )
            scores,_= decode_ragged(self.engine.runner.model, tokens, view)
            next_tokens=scores[:, -1].argmax(dim=-1).tolist()
            for request, token in zip(requests,next_tokens,strict=True):
                emitted[id(request)] = token

            start=end

    @torch.inference_mode()
    def tick(self):
        self.last_rows={}
        emitted={}

        # Snapshot continuing rows before admitting new requests
        continuing=[
            row for row, owner in enumerate(self.owners)
            if owner is not None
        ]

        for row,owner in enumerate(self.owners):
            if not self.waiting:
                break
            if owner is not None:
                continue

            request=self.waiting[0]
            if request.max_new_tokens:
                emitted[id(request)] = self._load_prompt(request,row)
            self.waiting.popleft()
            self.owners[row]=request
            self.active.append(request)

        self._decode_rows(continuing,emitted)

        self.last_rows={
            id(request): row
            for row, request in enumerate(self.owners)
            if request is not None
        }

        events=[]
        survivors=[]
        # Emit in admission order even when C occupies a lower row than B
        for request in self.active:
            if id(request) in emitted:
                token=emitted[id(request)]
                request.generated.append(token)
                events.append((request,token))

            if len(request.generated) == request.max_new_tokens:
                request.status=Status.FINISHED
                row=self.last_rows[id(request)]
                self.owners[row] = None
                if self.cache is not None:
                    self.cache.lengths[row]=0
                self.finished.append(request)
            else:
                request.status=Status.RUNNING
                survivors.append(request)

        self.active = survivors
        return events