import unittest

import torch

from flexneuart.models.train.amp import get_amp_processors


class TestAmp(unittest.TestCase):
    def test_disabled_amp(self):
        autocast, scaler = get_amp_processors(False, "cpu")
        with autocast():
            loss = torch.tensor(1.0)
        self.assertIs(scaler.scale(loss), loss)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_fp16_training(self):
        layer = torch.nn.Linear(4, 2).to("mps")
        with torch.no_grad():
            layer.weight.fill_(0.01)
            layer.bias.fill_(0.01)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        autocast, scaler = get_amp_processors(True, "mps")
        self.assertTrue(scaler.is_enabled())

        before = layer.weight.detach().clone()
        inputs = torch.full((2, 4), 0.01, device="mps")
        with autocast():
            scores = layer(inputs)
            self.assertEqual(scores.dtype, torch.float16)
            loss = scores.float().square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(torch.equal(layer.weight, before))
