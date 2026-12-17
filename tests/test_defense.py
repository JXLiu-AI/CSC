import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from csc.defense import CSC, optimize, sacu
from csc.verify import CONFIG


class TestMethod(unittest.TestCase):
    def test_affinity_and_detached_anchors(self):
        z = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        u = z.detach().clone().requires_grad_()
        score = sacu(z, u, CONFIG["sacu_temperature"])
        self.assertAlmostEqual(score.item(), np.log(2 * np.exp(10) + 2), places=5)
        score.backward()
        self.assertIsNone(u.grad)
        self.assertGreater(z.grad[0, 1].item(), 0)

    def test_anchor_settings(self):
        cfg = SimpleNamespace(**CONFIG)
        cfg.warmup_steps = 0
        cfg.sharpen_temperature = 1.0
        x = torch.tensor([[0.0, 1.0]])
        csc = CSC(None, None, torch.eye(2), cfg)
        with (
            patch.object(csc, "ensemble", return_value=x),
            patch(
                "csc.defense.optimize", return_value=torch.zeros_like(x)
            ) as optimize_input,
            patch.object(csc, "predict", return_value=x),
        ):
            csc.defend(x)
        optimize_input.assert_called_once()
        self.assertTrue(torch.allclose(optimize_input.call_args.args[-1], x.softmax(1)))

    def test_invalid_settings(self):
        for key, value in (
            ("warmup_steps", -1),
            ("sacu_temperature", 0),
            ("sharpen_temperature", float("nan")),
        ):
            cfg = SimpleNamespace(**{**CONFIG, key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                CSC(None, None, torch.eye(2), cfg)

    def test_projection_and_replay(self):
        images = torch.linspace(0, 1, 4 * 3 * 8 * 8).reshape(4, 3, 8, 8)
        cfg = SimpleNamespace(**CONFIG)

        def run():
            torch.manual_seed(1)
            return optimize(lambda x: x.flatten(1), images, cfg, 2, images.flatten(1))

        delta = run()
        self.assertTrue(torch.equal(delta, run()))
        self.assertLessEqual(delta.abs().max().item(), 4 / 255 + 1e-7)
        self.assertTrue(
            torch.all((images + delta >= -1e-7) & (images + delta <= 1 + 1e-7))
        )

    def test_full_cpu_branch(self):
        cfg = SimpleNamespace(**{**CONFIG, "views": 4})
        x = torch.linspace(0.1, 0.9, 3 * 3 * 16 * 16).reshape(3, 3, 16, 16)

        def encode(x):
            return x.mean(dim=(2, 3))

        csc = CSC(encode, encode, torch.eye(3), cfg)

        def run():
            np.random.seed(1)
            torch.manual_seed(1)
            return csc.defend(x)

        y = run()
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(y, run()))
