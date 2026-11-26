import torch

from cache.model_decode import prefill, decode
from engine.request import Status
from engine.scheduler import Scheduler

class BatchedScheduler(Scheduler):
    def __init__(self, engine, capacity=2, verify=False):
        super().__init__(engine, capacity)
        self.verify=verify
        self.model_calls = 0

    @torch.inference_mode()
    def tick(self):
        while self.waiting and len(self.active) < self.capacity:
            self.active.append(self.waiting.popleft())

        groups={}
        emitted={}
        model=self.engine.runner.model

        for request in self.active:
            if request.max_new_tokens == 0:
                request.status = Status.FINISHED
                continue
            
            phase='prefill' if request.kv is None else 'decode'
            length = (
                request.prompt.size(1)
                if phase =='prefill'
                else request.kv[0][0][0].size(1)
            )
            groups.setdefault((phase, length), []).append(request)

        for (phase, _), group in groups.items():
            if phase == "prefill":
                ids = torch.cat([r.prompt for r in group], dim=0)
                scores, layers = prefill(model, ids)

            else:
                # Each head's K and V: [1, T, D] -> [B, T, D].
                first = group[0].kv
                packed = [
                    [
                        tuple(
                            torch.cat(
                                [r.kv[l][h][j] for r in group],
                                dim=0,
                            )
                            for j in range(2)
                        )
                        for h in range(len(first[l]))
                    ]
                    for l in range(len(first))
                ]

                tokens = group[0].prompt.new_tensor(
                    [[r.generated[-1]] for r in group]
                )
                scores, layers = decode(model, tokens, packed)

            self.model_calls += 1

            # Debug-only reference checks.
            # Leave disabled during benchmarks.
            if self.verify:
                for row, request in enumerate(group):
                    expected = model(request.token_ids())[:, -1:]
                    torch.testing.assert_close(
                        scores[row:row + 1],
                        expected,
                        rtol=1e-5,
                        atol=1e-6,
                    )

            tokens = scores[:, -1, :].argmax(dim=-1).tolist()

            for row, (request, token) in enumerate(
                zip(group, tokens, strict=True)
            ):
                request.generated.append(token)

                done = len(request.generated) == request.max_new_tokens
                request.status = (
                    Status.FINISHED if done else Status.RUNNING
                )

                # Clone so one request cannot retain an entire
                # batch's underlying storage.
                request.kv = None if done else [
                    [
                        (
                            k[row:row + 1].clone(),
                            v[row:row + 1].clone(),
                        )
                        for k, v in layer
                    ]
                    for layer in layers
                ]

                emitted[id(request)] = token

        # Preserve scheduler order even when groups execute
        # in a different order.
        events = []
        survivors = []

        for request in self.active:
            if id(request) in emitted:
                events.append((request, emitted[id(request)]))

            if request.status == Status.FINISHED:
                self.finished.append(request)
            else:
                survivors.append(request)

        self.active = survivors
        return events