import torch


class ModelRunner:
    def __init__(self, model):
        self.model = model.eval()

    @torch.inference_mode()
    def forward(self, ids):
        return self.model(ids)
