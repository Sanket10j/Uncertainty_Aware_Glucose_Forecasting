import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import mock_open, patch

import torch

from forecast import evaluate, fit, load_windows
from forecast.data import HISTORY, LEADS, Windows, windows_in_segment
from forecast.evaluate import flag_metrics, interval_metrics
from forecast.pipeline import METHODS
from forecast.uncertainty import correction, mixture_cdf, mixture_quantile, widen


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_csv_splits_before_windowing(self):
        # Use row numbers to make boundary errors visible in either column.
        start = datetime(2000, 1, 1, tzinfo=timezone.utc)
        lines = ["patient_id,timestamp,glucose"]
        for i in reversed(range(200)):
            stamp = (start + timedelta(minutes=5 * i)).isoformat()
            for person in (1, 2):
                lines.append(f"{person},{stamp},{100 * person + i}")
        with patch("builtins.open", mock_open(read_data="\n".join(lines))):
            splits = load_windows("unused.csv")
        for split, first, last in zip(splits, (0, 120, 160), (119, 159, 199)):
            for person in (1, 2):
                mask = split.person == person
                self.assertEqual(split.history[mask].min(), 100 * person + first)
                self.assertEqual(split.target[mask].max(), 100 * person + last)

    def test_duplicate_times_are_checked_in_utc(self):
        lines = ("patient_id,timestamp,glucose\n"
                 "A,2000-01-01T01:00:00+01:00,100\n"
                 "A,2000-01-01T00:00:00Z,100\n")
        with patch("builtins.open", mock_open(read_data=lines)):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_windows("unused.csv")

    def test_horizons_are_relative_to_last_input(self):
        start = datetime(2000, 1, 1, tzinfo=timezone.utc)
        rows = [(start + timedelta(minutes=5 * i), i) for i in range(HISTORY + max(LEADS))]
        window = windows_in_segment(rows, person=1)
        self.assertEqual(window.history.shape, (1, HISTORY))
        self.assertEqual(window.target.tolist(), [[HISTORY - 1 + h for h in LEADS]])
        rows[-1] = (rows[-1][0] + timedelta(minutes=5), rows[-1][1])
        with self.assertRaises(ValueError):
            windows_in_segment(rows, person=1)

    def test_conformal_rank_by_lead(self):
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

    def test_interval_boundaries_are_inclusive(self):
        row = interval_metrics(torch.tensor([1., 3.]), torch.tensor([[1., 2., 3.]] * 2))
        self.assertEqual(row["picp"], 1)
        self.assertEqual(row["mpiw"], 2)

    def test_cutoff_and_undefined_rates(self):
        p = torch.tensor([0.3, 0.3, 0.1])
        row = flag_metrics(p, torch.tensor([True, False, True]), 0.3)
        self.assertEqual((row["hits"], row["false_flags"], row["missed"]), (1, 1, 1))
        empty = flag_metrics(p, torch.zeros(3, dtype=torch.bool), 1.0)
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])

    def test_all_heads_and_calibration_shapes(self):
        def batch(n, value):
            return Windows(torch.full((n, HISTORY), value), torch.full((n, 3), value),
                           torch.arange(n) % 2)

        train, val, test = batch(4, 100.), batch(9, 110.), batch(2, 120.)
        for method in METHODS:
            with self.subTest(method=method):
                model = fit(train, val, method=method, epochs=1)
                pred = model.predict(test.history)
                self.assertEqual(pred.raw.shape, (2, 3, 3))
                self.assertTrue((pred.calibrated.diff(dim=-1) >= 0).all())
                self.assertTrue(all(not net.training for net in model.models))
                self.assertEqual(pred.low_risk is None, method in ("quantile", "tube"))
                self.assertEqual(pred.high_risk is None, method in ("quantile", "tube"))
                report = evaluate(test, pred)
                self.assertEqual(len(report["intervals"]), 3 * 3 * 2)
                self.assertEqual(len(report["flags"]), 0 if method in ("quantile", "tube") else 3 * 3 * 2)


if __name__ == "__main__":
    unittest.main()
