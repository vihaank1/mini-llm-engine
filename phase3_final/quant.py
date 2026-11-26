"""Symmetric, per-output-channel INT8 weight storage for FP32 inference."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class Int8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        w = linear.weight.detach()
        if w.dtype != torch.float32:
            raise ValueError("This baseline expects FP32 weights")
        peak = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(peak == 0, 1.0, peak / 127)
        self.register_buffer("scale", scale)
        self.register_buffer("qweight", (w / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.in_features, self.out_features = linear.in_features, linear.out_features

    @property
    def weight(self):
        return self.qweight.float() * self.scale

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def quantize(model):
    result = copy.deepcopy(model)
    def replace(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, Int8Linear(child))
            else:
                replace(child)
    replace(result)
    return result.eval()


def model_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())
