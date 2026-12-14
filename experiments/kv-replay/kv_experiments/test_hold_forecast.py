import unittest
from dataclasses import replace

from hold_forecast import errors, fit
from simulator import Turn


class HoldForecastTests(unittest.TestCase):
    def test_session_weight_and_prior(self):
        train = [[Turn(10, 10, 11, 20)] for _ in range(4)]
        train[0] = [Turn(10, 10, 11, 10000)] * 100
        model = fit(train)
        self.assertEqual(model.predict(10, 10, 11), 14)
        self.assertEqual(model.predict(1, 1, 11), 11)

    def test_current_visible_features_only(self):
        model = fit([[Turn(3, 5, 2, 20)] for _ in range(8)])
        traces = [[Turn(3, 5, 2, 100), Turn(3, 5, 2, 200)]]
        other = [[Turn(3, 5, 2, 1), Turn(50, 100, 30, 300)]]
        pred = model.apply(traces)
        self.assertEqual(pred[0][0].estimate, model.apply(other)[0][0].estimate)
        self.assertEqual(pred[0][0], replace(traces[0][0], estimate=11))
        self.assertEqual(traces[0][0].estimate, 2)
        self.assertEqual(errors(traces, pred), dict(observations=2, changed=2,
                                                   baseline_mae_us=148.0, forecast_mae_us=139.0))

    def test_sparse_and_misaligned_inputs(self):
        with self.assertRaises(ValueError):
            fit([[Turn(2, 3, 5, 1)]] * 3)
        with self.assertRaises(ValueError):
            errors([[Turn(1, 2, 3, 4)]], [[Turn(1, 2, 1, 5)]])
        with self.assertRaises(ValueError):
            errors([[Turn(1, 2, 3, 4)]], [[]])


if __name__ == "__main__":
    unittest.main()
