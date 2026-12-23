import unittest

import torch
import torch.nn.functional as F

from surround.worldsight.encoder import padded_input, _optimized_norm


class PaddingTests(unittest.TestCase):
    def test_exact_halo(self):
        for dtype in (torch.float32, torch.bfloat16):
            for t in (1, 4, 8):
                x = torch.randn(1, 3, t, 5, 7).to(dtype)
                for pad in ((1, 1, 1, 1, 2, 0), (0, 0, 0, 0, 2, 0),
                            (0, 0, 0, 0, 0, 0)):
                    for n in range(pad[4]+1):
                        cache = torch.randn(1, 3, n, 5, 7).to(dtype) if n else None
                        expected_pad = (*pad[:4], pad[4]-n, pad[5])
                        expected = F.pad(torch.cat((cache, x), 2) if n else x,
                                         expected_pad)
                        actual = padded_input(x, cache, pad)
                        self.assertTrue(torch.equal(expected, actual))
                        self.assertEqual(expected.stride(), actual.stride())
                        self.assertTrue(actual.is_contiguous())


class NormTests(unittest.TestCase):
    def test_exact_rounding(self):
        for dtype in (torch.float32, torch.bfloat16):
            for channel_first in (True, False):
                x = torch.randn(1, 3, 4, 5, 7).to(dtype)
                shape = (3, 1, 1, 1) if channel_first else (7,)
                class Layer:
                    pass
                layer = Layer()
                layer.gamma = torch.randn(shape).to(dtype)
                layer.bias = torch.randn(shape).to(dtype)
                layer.scale = (3 if channel_first else 7)**0.5
                layer.channel_first = channel_first
                def original(layer, x):
                    return (F.normalize(x, dim=1 if layer.channel_first else -1)
                            * layer.scale * layer.gamma + layer.bias)
                self.assertTrue(torch.equal(original(layer, x),
                                            _optimized_norm(original)(layer, x)))


if __name__ == "__main__":
    unittest.main()
