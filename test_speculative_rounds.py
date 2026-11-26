import unittest
import torch
from engine.speculative import speculate
from phase3_final.check import naive
from phase3_final.models import TinyGPT


class RoundTest(unittest.TestCase):
    @torch.inference_mode()
    def test_forced_rejections(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        target = TinyGPT(12, 16).eval()
        prompt = torch.tensor([[2, 5, 1]])

        class Draft(torch.nn.Module):
            block_size = target.block_size

            def forward(self, ids):
                scores = target(ids)
                if ids.size(1) == prompt.size(1) + offset:
                    scores = scores.roll(1, dims=-1)
                return scores

        draft = Draft().eval()
        for cached in getattr(self, "modes", (False, True)):
            for offset in (0, 1, 2, 99):
                for budget in (0, 1, 2, 3, 8, 13):
                    with self.subTest(cached=cached, offset=offset, budget=budget):
                        actual, rounds = speculate(target, draft, prompt, budget, cached=cached)
                        self.assertTrue(torch.equal(actual, naive(target, prompt, budget)))
                        count = min(3, budget)
                        if count:
                            self.assertEqual(rounds[0], (count, min(offset, count)))
                        else:
                            self.assertEqual(rounds, [])
