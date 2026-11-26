from cache.model_decode import prefill, decode
from engine.request import Status
from model.sampling import greedy


class LLMEngine:
    def __init__(self, runner):
        self.runner = runner

    def step(self, request):
        if request.status == Status.FINISHED:
            return None

        model = self.runner.model
        if request.prompt.size(1) + request.max_new_tokens > model.block_size:
            raise ValueError("Request exceeds context window")

        if request.max_new_tokens == 0:
            request.status = Status.FINISHED
            return None

        scores = self.runner.forward(request.token_ids())
        token = greedy(scores[:, -1, :]).item()
        request.generated.append(token)

        done = len(request.generated) == request.max_new_tokens
        request.status = Status.FINISHED if done else Status.RUNNING
        return token

    def step_cached(self, request):
        if request.status == Status.FINISHED:
            return None

        model = self.runner.model
        if request.prompt.size(1) + request.max_new_tokens > model.block_size:
            raise ValueError("Request exceeds context window")

        if request.max_new_tokens == 0:
            request.status = Status.FINISHED
            return None

        if request.kv is None:
            scores, kv = prefill(model, request.prompt)
        else:
            last_token = request.prompt.new_tensor(
                [[request.generated[-1]]]
            )
            scores, kv = decode(model, last_token, request.kv)

        token = greedy(scores[:, -1, :]).item()
        request.generated.append(token)

        done = len(request.generated) == request.max_new_tokens
        request.kv = None if done else kv
        request.status = Status.FINISHED if done else Status.RUNNING
        return token