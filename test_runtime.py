import unittest
from unittest.mock import patch

import torch

from generate import generate
from model import TinyGPT
from runtime import generate_naive


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.model = TinyGPT(vocab_size=12, block_size=16).eval()

    def test_matches_reference(self):
        for sequence in ([3], [1, 2, 3, 4, 5, 6], list(range(8))):
            for count in (0, 1, 8):
                with self.subTest(sequence=sequence, count=count):
                    prompt = torch.tensor([sequence])
                    original = prompt.clone()
                    expected = generate(self.model, original, count, top_k=1)
                    with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
                        output = generate_naive(self.model, prompt, count)
                    lengths = [call.args[0].shape[1] for call in forward.call_args_list]
                    self.assertEqual(lengths, list(range(len(sequence), len(sequence) + count)))
                    self.assertTrue(torch.equal(output, expected))
                    self.assertTrue(torch.equal(prompt, original))

    def test_invalid_inputs(self):
        for prompt, count in ((torch.empty((1, 0), dtype=torch.long), 1),
                              (torch.tensor([[1]]), -1), (torch.tensor([[1]]), 16)):
            with self.subTest(count=count), self.assertRaises(ValueError):
                generate_naive(self.model, prompt, count)


if __name__ == "__main__":
    unittest.main()
