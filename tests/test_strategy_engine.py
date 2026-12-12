import unittest
import numpy as np
import pandas as pd

from strategy_engine import add_indicators, backtest_strategy, summarize_backtest

class StrategyEngineTests(unittest.TestCase):
    def sample_data(self, n=180):
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = np.linspace(10, 18, n) + np.sin(np.arange(n)/5)*0.15
        return pd.DataFrame({
            "date": dates, "open": close*0.999, "high": close*1.02,
            "low": close*0.98, "close": close, "volume": np.full(n, 100000.0)
        })

    def test_indicators_and_signal_columns_exist(self):
        data = add_indicators(self.sample_data())
        for col in ["MA20", "MA60", "RSI14", "ATR14", "golden_cross", "pullback", "breakout"]:
            self.assertIn(col, data.columns)
        self.assertTrue(data["MA60"].notna().any())

    def test_signal_executes_no_earlier_than_next_session(self):
        data = add_indicators(self.sample_data(100))
        data["golden_cross"] = False
        data.loc[99, "golden_cross"] = True
        trades, curve = backtest_strategy(data, "golden_cross")
        self.assertTrue(trades.empty)
        self.assertEqual(len(curve), len(data))

    def test_backtest_summary_schema(self):
        data = add_indicators(self.sample_data())
        data["golden_cross"] = False
        data.loc[100, "golden_cross"] = True
        data.loc[135, "golden_cross"] = True
        trades, curve = backtest_strategy(data, "golden_cross", initial_cash=5000, risk_budget=100)
        self.assertEqual(len(curve), len(data))
        summary = summarize_backtest(trades, curve, 5000)
        self.assertIn("最大回撤(%)", summary)
        self.assertIn("盈利因子", summary)

if __name__ == "__main__":
    unittest.main()
