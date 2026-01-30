import unittest
import pandas as pd
from strategies.advanced_autogluon_predictor import AdvancedKL8Predictor


class TestAutoGluonTSRefactor(unittest.TestCase):
    def test_build_timeseries_long_df_uses_datetime(self):
        predictor = AdvancedKL8Predictor(data_path="data/kl8/kl8_data.csv")
        df = pd.read_csv("data/kl8/kl8_data.csv").head(5)
        long_df, static_df = predictor._build_timeseries_long_df(df)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(long_df["timestamp"]))

    def test_select_quantiles_for_chronos(self):
        predictor = AdvancedKL8Predictor()
        qs = predictor._select_quantiles("chronos")
        self.assertEqual(qs, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    def test_validate_ensemble_config_filters_incompatible(self):
        predictor = AdvancedKL8Predictor()
        allowed, skipped = predictor._validate_ensemble_config()
        self.assertIn("PerQuantileTabular", skipped)
        self.assertIn("LinearStacker", skipped)

    def test_timeseries_dataframe_uses_datetime_index(self):
        predictor = AdvancedKL8Predictor(data_path="data/kl8/kl8_data.csv")
        ts = predictor.load_and_prepare_data()
        self.assertEqual(ts.freq, "D")


if __name__ == "__main__":
    unittest.main()
