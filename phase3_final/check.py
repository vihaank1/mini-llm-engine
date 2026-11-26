import unittest
import torch
from torch import nn
from .models import TinyGPT
from .quant import Int8Linear, quantize, model_bytes
from .speculative import cached_greedy, chunk, speculative


def naive(model, ids, n):
    for _ in range(n):
        token = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat((ids, token), dim=1)
    return ids


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = TinyGPT(12, 16).eval()
        self.ids = torch.tensor([[2, 5, 1]])

    @torch.inference_mode()
    def test_quantization(self):
        layer = nn.Linear(16, 8)
        layer.weight[0].zero_()
        q = Int8Linear(layer)
        self.assertTrue(((q.weight-layer.weight).abs() <= q.scale/2 + 1e-7).all())
        x = torch.randn(2, 5, 16)
        bound = x.abs().sum(-1, keepdim=True) * q.scale.T / 2
        self.assertTrue(((q(x)-layer(x)).abs() <= bound + 1e-6).all())
        model = quantize(self.model)
        self.assertLess(model_bytes(model), model_bytes(self.model))
        self.assertTrue(torch.isfinite(model(self.ids)).all())
        self.assertTrue(torch.equal(naive(model, self.ids, 8), cached_greedy(model, self.ids, 8)))

    @torch.inference_mode()
    def test_verifier_logits(self):
        ids = torch.tensor([[1, 5, 7, 2, 4, 9]])
        for split in range(1, ids.size(1)):
            _, cache = chunk(self.model, ids[:, :split], None)
            scores, _ = chunk(self.model, ids[:, split:], cache)
            torch.testing.assert_close(scores, self.model(ids)[:, split:], rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_acceptance_branches(self):
        target = self.model
        class Draft(nn.Module):
            block_size = 16
            def __init__(self, reject_position):
                super().__init__()
                self.reject_position = reject_position
            def forward(self, ids):
                scores = target(ids)
                if ids.size(1) == self.reject_position:
                    scores = scores.roll(1, dims=-1)
                return scores
        for reject, expected in ((3, 0), (4, 1), (5, 2), (99, 3)):
            draft = Draft(reject).eval()
            actual, stats = speculative(target, draft, self.ids, 3)
            self.assertTrue(torch.equal(actual, naive(target, self.ids, 3)))
            # Only the initial round can reject at the specified absolute position.
            self.assertEqual(stats["accepted"], expected + max(0, 3-expected-1))
            for budget in (0, 1, 8, 13):
                actual, _ = speculative(target, draft, self.ids, budget)
                self.assertTrue(torch.equal(actual, naive(target, self.ids, budget)))
        with self.assertRaises(ValueError):
            speculative(target, target, self.ids, 14)


if __name__ == "__main__":
    unittest.main()
