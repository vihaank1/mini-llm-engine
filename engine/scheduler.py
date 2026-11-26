from collections import deque

from engine.request import Status


class Scheduler:
    def __init__(self, engine, capacity=2):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")

        self.engine = engine
        self.capacity = capacity
        self.waiting = deque()
        self.active = []
        self.finished = []

    def submit(self, request):
        if (
            request.status != Status.WAITING
            or request.generated
            or request.kv is not None
        ):
            raise ValueError("Submit a fresh request")

        for collection in (self.waiting, self.active, self.finished):
            if any(existing is request for existing in collection):
                raise ValueError("This request was already submitted")

        model = self.engine.runner.model
        if request.prompt.size(1) + request.max_new_tokens > model.block_size:
            raise ValueError("Request exceeds context window")

        self.waiting.append(request)

    def tick(self):
        # Fill available slots in arrival order.
        while self.waiting and len(self.active) < self.capacity:
            self.active.append(self.waiting.popleft())

        survivors = []
        events = []

        # Give each active request one generation step.
        for request in self.active:
            token = self.engine.step_cached(request)

            if token is not None:
                events.append((request, token))

            if request.status == Status.FINISHED:
                self.finished.append(request)
            else:
                survivors.append(request)

        self.active = survivors
        return events