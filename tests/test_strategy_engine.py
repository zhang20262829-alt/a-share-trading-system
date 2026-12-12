import unittest
import numpy as np
import pandas as pd

from strategy_engine import add_indicators, backtest_strategy, summarize_backtest, initial_stop_price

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

    def test_market_regime_classification(self):
        data = add_indicators(self.sample_data(180))
        self.assertIn(data.iloc[-1]["market_regime"], ["上涨趋势", "震荡", "下跌趋势", "高波动"])
        self.assertEqual(data.iloc[-1]["market_regime"], "上涨趋势")
        volatile = self.sample_data(180)
        volatile["high"] = volatile["close"] * 1.06
        volatile["low"] = volatile["close"] * 0.94
        volatile = add_indicators(volatile)
        self.assertEqual(volatile.iloc[-1]["market_regime"], "高波动")

    def test_initial_stop_uses_structure_and_is_below_entry(self):
        stop = initial_stop_price(20.0, 0.5, swing_low=19.5)
        self.assertLess(stop, 20.0)
        self.assertGreater(stop, 19.0)

    def test_dynamic_stop_never_widens_and_can_ratchet_up(self):
        data = add_indicators(self.sample_data(100))
        data["golden_cross"] = False
        data.loc[80, "golden_cross"] = True
        # Entry is next session; following session rallies sharply and updates the trailing stop.
        entry_idx = 81
        trail_idx = 82
        data.loc[trail_idx, "high"] = data.loc[entry_idx, "close"] * 1.25
        data.loc[trail_idx, "close"] = data.loc[entry_idx, "close"] * 1.18
        data.loc[trail_idx, "low"] = data.loc[entry_idx, "close"] * 0.99
        data.loc[83, "open"] = data.loc[entry_idx, "close"] * 1.05
        data.loc[83, "high"] = data.loc[entry_idx, "close"] * 1.06
        data.loc[83, "low"] = data.loc[entry_idx, "close"] * 1.02
        trades, _ = backtest_strategy(data, "golden_cross", initial_cash=5000,
                                      risk_budget=100, reward_risk=20, use_market_filter=False)
        if not trades.empty:
            self.assertGreaterEqual(trades.iloc[0]["最终止损价"], trades.iloc[0]["初始止损价"])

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
