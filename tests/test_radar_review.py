import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from leader_review import prepare_events, summarize_events
from leader_radar import attach_pool, build_leader_radar, compare_scans, scan_groups


class RadarScanTests(unittest.TestCase):
    def setUp(self):
        self.members = pd.DataFrame({
            "代码": list(range(1, 9)), "名称": list("甲乙丙丁戊己") + ["*ST甲", "停牌"],
            "最新价": [10] * 8, "涨跌幅": [10, 6, 5, 3, 2, -1, 9, 4],
            "换手率": [6] * 8, "成交额": [80, 70, 60, 50, 40, 30, 1, 0]})
        def boards():
            return pd.DataFrame({"名称": ["同名"], "涨幅": [2]})
        def members(symbol):
            return self.members
        ak = SimpleNamespace(stock_board_industry_name_em=boards, stock_board_concept_name_em=boards,
                             stock_board_industry_cons_em=members, stock_board_concept_cons_em=members)
        self.stocks = build_leader_radar(ak)[1]
        self.stocks["采集时间"] = "2026-12-10 09:40:00"

    def test_top_three_and_distinct_watchlist(self):
        d = self.stocks
        self.assertEqual(len(d), 12)
        self.assertEqual(len(d[d["板内排名"] <= 3]), 6)
        self.assertEqual(set(d[d["启动观察"]]["代码"]), {"000002", "000003"})
        self.assertNotIn("启动领先分", d)

    def test_pool_confirmation_needs_matching_price(self):
        pool = pd.DataFrame({"代码": [1, 2], "最新价": [10, 9], "首次封板时间": ["093001", "131500"],
                             "最后封板时间": [103001, 131500], "炸板次数": [1, 0], "连板数": [2, 1],
                             "封板资金": [24, 8], "成交额": [80, 0]})
        d = attach_pool(self.stocks, pool).groupby("代码").first()
        self.assertEqual(d.loc["000001", "封板核验"], "二板 · 炸板回封")
        self.assertEqual(d.loc["000001", "首次封板时间"], "09:30:01")
        self.assertEqual(d.loc["000001", "封单占成交额%"], 30)
        self.assertEqual(d.loc["000002", "封板核验"], "行情不同步")
        self.assertTrue(pd.isna(d.loc["000002", "首次封板时间"]))
        self.assertEqual(d.loc["000003", "封板核验"], "未核验")

    def test_no_survivor_filter_or_stale_confirmations(self):
        later = self.stocks[self.stocks["代码"] != "000002"].copy()
        later["采集时间"] = "2026-12-10 10:01:00"
        later.loc[later["代码"].eq("000003"), "成交额"] += 10
        comparison = compare_scans(self.stocks, later)
        summary = scan_groups(comparison)
        self.assertEqual(len(comparison), len(self.stocks))
        self.assertEqual(summary.iloc[0]["未核对"], 2)
        self.assertEqual(summary.iloc[0]["持续领先占比%"], 100)
        self.assertEqual(summary.iloc[1]["未核对"], 4)
        self.assertTrue(comparison.loc[~comparison["可核对"], "后续前三"].isna().all())

    def test_reject_cached_or_other_day(self):
        for stamp in ["2026-12-10 09:41:00", "2026-12-11 09:50:00"]:
            with self.assertRaises(ValueError):
                compare_scans(self.stocks, self.stocks.assign(采集时间=stamp))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.daily = pd.DataFrame({
            "date": ["2026-12-01"] * 2 + ["2026-12-02"] * 5,
            "code": list(range(1, 8)), "board": ["MAIN"] * 7, "is_st": [False] * 6 + [True],
            "is_one_word": [0] * 5 + [1, 0], "streak": [1] * 7, "close_raw": [10] * 7,
            "next_open_gap": [0, 0, .05, -1, None, 0, 0], "next_close_pct": [.1, .1, 0, 0, None, 0, 0],
            "next_is_limit": [1, 1, 0, 0, None, 0, 0]})

    def test_missing_and_day_weighting(self):
        d = prepare_events(self.daily)
        self.assertEqual(len(d), 5)
        self.assertEqual(d["有效"].sum(), 3)
        t = summarize_events(d).iloc[0]
        self.assertEqual(t["收涨率%"], 66.67)
        self.assertEqual(t["日等权开盘至收盘%"], 2.62)
        self.assertEqual(t["开盘至收盘%"], 5.08)
        self.assertTrue(summarize_events(d, "回封").empty)

    def test_no_inference_for_unmatched_seal(self):
        s = pd.DataFrame({"交易日": self.daily.date[:3], "代码": [1, 2, 3], "开板次数(空=未开板)": [None, 2, 0],
                          "首封时刻": ["09:45", "10:00", "14:22"], "收盘价": [10, 10, 9], "连板天数": [1, 1, 1]})
        d = prepare_events(self.daily, s)
        self.assertEqual(d["封板情况"].tolist()[:3], ["未开板", "炸板回封", "缺记录"])
        self.assertEqual(summarize_events(d, "首封")["样本数"].sum(), 2)
        with self.assertRaises(ValueError):
            prepare_events(pd.concat([self.daily, self.daily]))

    def test_pinned_summary(self):
        stats = pd.read_csv(Path(__file__).resolve().parents[1] / "radar_sample.csv")
        self.assertEqual(stats.groupby("分组")["样本数"].sum().to_dict(), {"板次": 2310, "回封": 1144, "首封": 1144})
