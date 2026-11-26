from dataclasses import dataclass, field
from enum import Enum

import torch


class Status(str, Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"


@dataclass
class Request:
    prompt: torch.Tensor
    max_new_tokens: int

    status: Status = field(default=Status.WAITING, init=False)
    generated: list[int] = field(default_factory=list, init=False)
    kv: list | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if (
            self.prompt.ndim != 2
            or self.prompt.size(0) != 1
            or self.prompt.size(1) == 0
        ):
            raise ValueError("Expected one nonempty prompt shaped [1, T]")

        if self.prompt.dtype != torch.long:
            raise ValueError("Token IDs must use torch.long")

        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")

        self.prompt = self.prompt.clone()

    def token_ids(self):
        suffix = self.prompt.new_tensor(self.generated).reshape(1, -1)
        return torch.cat((self.prompt, suffix), dim=1)