import unittest

import torch
from scipy.stats import norm
from torch.distributions import Categorical, MixtureSameFamily, Normal

from forecast import evaluate
from forecast.data import HISTORY, Windows
from forecast.mixture import mixture_nll, mixture_parameters, mixture_variance
from forecast.model import Forecaster
from forecast.pipeline import ForecastModel
from forecast.uncertainty import Prediction, mixture_cdf, mixture_quantile


class MixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_likelihood_and_gradients(self):
        raw = torch.linspace(-4, 4, 36).reshape(2, 3, 6).requires_grad_()
        params = mixture_parameters(raw)
        log_weight, mean, std = params.unbind(-1)
        torch.testing.assert_close(log_weight.exp().sum(-1), torch.ones(2, 3))
        self.assertTrue((std > 0).all())
        reference = MixtureSameFamily(Categorical(logits=log_weight), Normal(mean, std))
        target = torch.tensor([[1., 0., -1.], [0., 0., 0.]])
        loss = mixture_nll(params, target)
        torch.testing.assert_close(loss, -reference.log_prob(target).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_spread_changes_only_the_selected_horizon(self):
        net = Forecaster("mixture").eval()
        history = torch.ones(1, HISTORY) * 110
        with torch.no_grad():
            before = net(history)
            net.head.bias.view(3, 2, 3)[1, :, 2].add_(1.)
            after = net(history)
        torch.testing.assert_close(before[:, [0, 2]], after[:, [0, 2]])
        torch.testing.assert_close(before[..., :2], after[..., :2])
        self.assertTrue((after[:, 1, :, 2] > before[:, 1, :, 2]).all())

    def test_weighted_quantiles_and_total_variance(self):
        w = torch.tensor([.25, .75])
        mu = torch.tensor([0., 4.])
        std = torch.tensor([1., 2.])
        # Weighted component variance 3.25 plus variance of component means 3.
        self.assertAlmostEqual(mixture_variance(w, mu, std).item(), 6.25)
        for q in (.05, .50, .95):
            x = mixture_quantile(q, mu, std, w)
            expected = .25 * norm.cdf(x.item()) + .75 * norm.cdf(x.item(), 4, 2)
            self.assertAlmostEqual(expected, q, places=5)
            self.assertAlmostEqual(mixture_cdf(x, mu, std, w).item(), q, places=5)

    def test_tail_probabilities_and_alert_counts(self):
        # Fixed component centers at 70 and 180 mg/dL, with SD 10 mg/dL.
        class FixedHead:
            def __call__(self, history):
                w = torch.tensor([[.9, .1], [.5, .5], [.1, .9]])
                m = torch.tensor([-2.75, 2.75]).expand_as(w)
                params = torch.stack((w.log(), m, torch.full_like(w, .5)), -1)
                return params.expand(len(history), -1, -1, -1)

        model = ForecastModel("mixture", [FixedHead()], torch.ones(3), seed=0)
        data = Windows(torch.full((1, HISTORY), 125.), torch.tensor([[69., 125., 181.]]),
                       torch.tensor([1]))
        pred = model.predict(data.history)
        torch.testing.assert_close(pred.low_risk, torch.tensor([[.45, .25, .05]]))
        torch.testing.assert_close(pred.high_risk, torch.tensor([[.05, .25, .45]]))
        torch.testing.assert_close(pred.variance, torch.tensor([[1189., 3125., 1189.]]))
        alerts = pred.alerts(cutoff=.30)
        self.assertEqual(alerts["low"].tolist(), [[True, False, False]])
        self.assertEqual(alerts["high"].tolist(), [[False, False, True]])
        report = evaluate(data, pred, cutoff=.30)
        for row in report["flags"]:
            j = [15, 30, 60].index(row["minutes"])
            self.assertEqual(row["hits"], int(alerts[row["event"]][0, j]))
            self.assertEqual(row["false_flags"], 0)

    def test_alerts_require_probabilities_and_include_the_cutoff(self):
        bands = torch.zeros(1, 3, 3)
        with self.assertRaises(ValueError):
            Prediction(bands, bands, None, None).alerts()
        p = torch.tensor([[.29, .30, .31]])
        pred = Prediction(bands, bands, p, p)
        self.assertEqual(pred.alerts(.30)["low"].tolist(), [[False, True, True]])
        with self.assertRaises(ValueError):
            pred.alerts(-.1)
