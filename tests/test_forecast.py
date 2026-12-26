import unittest

import torch

from forecast.data import HISTORY, LEADS, boundaries, make_windows, simulate
from forecast.evaluate import correction, flags, intervals, widen
from forecast.model import Forecaster, mixture_cdf, mixture_quantile, predict


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.traces = simulate(7)

    def test_every_window_stays_in_its_person_and_split(self):
        for part in range(3):
            data = make_windows(self.traces, part)
            for i, trace in enumerate(self.traces):
                start, stop = boundaries(len(trace))[part:part + 2]
                mask = data.person == i
                origin = data.origin[mask]
                self.assertGreaterEqual(int(origin.min()) - HISTORY + 1, start)
                self.assertLess(int(origin.max()) + max(LEADS), stop)
                torch.testing.assert_close(data.last[mask], trace[origin])
                for j, lead in enumerate(LEADS):
                    torch.testing.assert_close(data.target[mask, j], trace[origin + lead])

    def test_held_out_values_cannot_change_fit_or_calibration(self):
        trace = self.traces[0]
        other = trace.clone()
        other[boundaries(len(trace))[2]:] += 1000
        for part in [0, 1]:
            a, b = (make_windows([t], part) for t in (trace, other))
            for key in vars(a):
                torch.testing.assert_close(getattr(a, key), getattr(b, key))
        torch.testing.assert_close(correction(a.last[:, None, None].expand(-1, 3, 3), a.target),
                                   correction(b.last[:, None, None].expand(-1, 3, 3), b.target))

    def test_future_targets_do_not_change_initial_prediction(self):
        trace = self.traces[0]
        first = make_windows([trace], 2)
        other = trace.clone()
        other[first.origin[0] + 1:] += 500
        second = make_windows([other], 2)
        self.assertFalse(torch.equal(first.target[0], second.target[0]))
        models = [Forecaster().eval(), Forecaster(quantiles=True).eval()]
        for (_, a, _), (_, b, _) in zip(predict(models, first, 8), predict(models, second, 8)):
            torch.testing.assert_close(a[0], b[0])
            self.assertTrue((a.diff(dim=-1) >= 0).all())

    def test_finite_sample_rank_by_lead(self):
        target = torch.arange(1, 21).float()[:, None] * torch.tensor([1, 2, 3])
        bands = torch.zeros(20, 3, 3)
        offset = correction(bands, target)
        torch.testing.assert_close(offset, torch.tensor([19., 38., 57.]))
        self.assertTrue((widen(bands, offset)[..., 1] == 0).all())
        with self.assertRaises(ValueError):
            correction(bands[:3], target[:3])

    def test_mixture_inversion_and_known_normal(self):
        mu = torch.tensor([[-2., 0.], [4., 0.]])
        sigma = torch.tensor([[1., 1.], [2., 1.]])
        for q in [0.05, 0.5, 0.95]:
            value = mixture_quantile(q, mu, sigma)
            torch.testing.assert_close(mixture_cdf(value, mu, sigma), torch.full((2,), q))
        self.assertAlmostEqual(float(value[1]), 1.644854, places=5)

    def test_coverage_boundaries_and_flag_counts(self):
        data = make_windows([self.traces[0]], 2)
        data.target.fill_(70)
        data.target[0] = 69
        bands = torch.tensor([70., 75., 80.]).expand(len(data.x), 3, 3)
        row = next(intervals(data, bands))
        self.assertAlmostEqual(row["picp"], 1 - 1 / len(data.x), places=6)
        self.assertAlmostEqual(row["mpiw"], 10)
        p = torch.zeros_like(data.target)
        p[:2] = 0.30
        low, _, _, high, *_ = flags(data, (p, torch.zeros_like(p)))
        self.assertEqual((low["hits"], low["false_flags"], low["missed"]), (1, 1, 0))
        self.assertIsNone(high["recall"])
        self.assertIsNone(high["precision"])


if __name__ == "__main__":
    unittest.main()
