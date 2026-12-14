import unittest
import pandas as pd

from leader_radar import normalize_spot, normalize_boards, score_board_members, _limit_pct


class LeaderRadarTests(unittest.TestCase):
    def test_normalize_spot_chinese_columns(self):
        raw = pd.DataFrame({
            "代码": ["000001", "300750"],
            "名称": ["平安银行", "宁德时代"],
            "最新价": ["10.2", "180.5"],
            "涨跌幅": ["2.5", "8.0"],
            "成交额": ["100000000", "2000000000"],
            "换手率": ["1.2", "3.4"],
        })
        out = normalize_spot(raw)
        self.assertEqual(len(out), 2)
        self.assertEqual(float(out.loc[0, "涨跌幅"]), 2.5)
        self.assertEqual(float(out.loc[1, "成交额"]), 2000000000)

    def test_board_normalization(self):
        raw = pd.DataFrame({"板块名称": ["半导体", "旅游"], "涨跌幅": ["3.2", "-0.5"]})
        out = normalize_boards(raw, "概念")
        self.assertEqual(list(out["板块"]), ["半导体", "旅游"])
        self.assertEqual(float(out.iloc[0]["板块涨幅"]), 3.2)

    def test_limit_thresholds(self):
        self.assertEqual(_limit_pct("300750", "宁德时代"), 20.0)
        self.assertEqual(_limit_pct("600000", "浦发银行"), 10.0)
        self.assertEqual(_limit_pct("600000", "ST某某"), 5.0)

    def test_relative_strength_and_score(self):
        raw = pd.DataFrame({
            "代码": ["000001", "000002", "300750"],
            "名称": ["甲", "乙", "丙"],
            "最新价": [10, 10, 10],
            "涨跌幅": [9.8, 4.0, 2.0],
            "成交额": [900000000, 300000000, 100000000],
            "换手率": [8, 5, 2],
        })
        out = score_board_members(raw, "测试板块", 3.0)
        self.assertGreater(float(out.iloc[0]["龙头评分"]), float(out.iloc[-1]["龙头评分"]))
        lead = out[out["代码"] == "000001"].iloc[0]
        self.assertAlmostEqual(float(lead["LRI"]), 6.8, places=5)
        self.assertEqual(lead["候选阶段"], "涨停进攻")


if __name__ == "__main__":
    unittest.main()
