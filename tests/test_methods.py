import math
import unittest

import torch

from forecast import fit
from forecast.adaptive import adaptive_offset, adaptive_offsets
from forecast.data import HISTORY, Windows
from forecast.losses import evidential_loss, predictive_t, tube_loss
from forecast.pipeline import METHODS
from forecast.uncertainty import evidential_forecast


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tube_cases_and_boundaries(self):
        lower = torch.tensor(1.)
        upper = torch.tensor(5.)
        for y, expected in [(0, .9), (1, 0), (2, .1), (3, .2), (4, .1), (5, 0), (6, .9)]:
            with self.subTest(target=y):
                loss = tube_loss(lower, upper, torch.tensor(float(y)))
                self.assertAlmostEqual(loss.item(), expected)

    def test_tube_gradients_move_the_correct_endpoint(self):
        for y, dl, du in [(0, .9, 0), (2, -.1, 0), (4, 0, .1), (6, 0, -.9)]:
            lower = torch.tensor(1., requires_grad=True)
            upper = torch.tensor(5., requires_grad=True)
            tube_loss(lower, upper, torch.tensor(float(y))).backward()
            self.assertAlmostEqual(lower.grad.item(), dl)
            self.assertAlmostEqual(upper.grad.item(), du)

    def test_evidential_parameters_and_objective(self):
        # These parameters give a standard Student t with four degrees of freedom.
        params = torch.tensor([0., 1., 2., 1.], requires_grad=True)
        dist = predictive_t(params)
        self.assertEqual(dist.df.item(), 4.)
        self.assertEqual(dist.scale.item(), 1.)
        loss = evidential_loss(params, torch.tensor(1.))
        expected = -math.log(3 / 8) + 2.5 * math.log(1.25) + .04
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(params.grad).all())

    def test_evidential_units_and_symmetry(self):
        params = torch.tensor([[[0., 1., 2., 1.]]])
        bands, low, high = evidential_forecast(params, torch.tensor([[125.]]))
        self.assertAlmostEqual(bands[0, 0, 2].item(), 125 + 20 * 2.131847, places=4)
        self.assertAlmostEqual(bands[0, 0, 0].item(), 125 - 20 * 2.131847, places=4)
        torch.testing.assert_close(low, high)
        self.assertTrue(0 < low.item() < .05)

    def test_adaptive_update_direction_and_delay(self):
        # Fifty reference ranks. With a 12-step lead the first update uses index 61.
        scores = torch.zeros(100)
        scores[:50] = torch.arange(1, 51)
        scores[50:61] = 100
        self.assertEqual(adaptive_offset(scores, 12), 46)
        scores[61] = 100
        self.assertEqual(adaptive_offset(scores, 12), 47)
        # At the shorter lead, earlier misses are already available.
        self.assertGreater(adaptive_offset(scores, 3), 46)
        scores[50:] = 0
        self.assertLess(adaptive_offset(scores, 3), 46)
        with self.assertRaises(ValueError):
            adaptive_offset(scores[:23], 12)

    def test_person_and_horizon_isolation(self):
        bands = torch.zeros(200, 3, 3)
        people = torch.arange(200) % 2
        targets = torch.arange(100.).repeat_interleave(2)[:, None].repeat(1, 3)
        before = adaptive_offsets(bands, targets, people)
        targets[people == 0, 1] += 50
        after = adaptive_offsets(bands, targets, people)
        torch.testing.assert_close(before[1], after[1])
        torch.testing.assert_close(after[0] - before[0], torch.tensor([0., 50., 0.]))

    def test_adaptive_prediction_uses_frozen_offsets(self):
        def batch(n):
            return Windows(torch.full((n, HISTORY), 100.), torch.full((n, 3), 105.),
                           torch.arange(n) % 2)

        train, val, test = batch(4), batch(48), batch(4)
        for method in METHODS:
            with self.subTest(method=method):
                model = fit(train, val, method=method, calibrator="adaptive", epochs=1)
                offsets = torch.stack([model.offset[i] for i in test.person.tolist()])
                with self.assertRaisesRegex(ValueError, "person"):
                    model.predict(test.history)
                with self.assertRaisesRegex(ValueError, "person"):
                    model.predict(test.history, person=test.person + 10)
                pred = model.predict(test.history, person=test.person)
                torch.testing.assert_close(pred.calibrated[..., 0], pred.raw[..., 0] - offsets)
                torch.testing.assert_close(pred.calibrated[..., 1], pred.raw[..., 1])
                torch.testing.assert_close(pred.calibrated[..., 2], pred.raw[..., 2] + offsets)
                test.target.add_(500.)
                again = model.predict(test.history, person=test.person)
                torch.testing.assert_close(pred.calibrated, again.calibrated)
