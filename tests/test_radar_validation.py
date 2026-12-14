import unittest

import pandas as pd

from radar_validation import FIELDS, judge, replay, summary, paired_interval


class LeaderValidationTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(5):
            for j, pct in enumerate([9, 5, 4, 0, -3, -3]):
                rows.append([f"2026120{i+1}", str(j + 1).zfill(6), "测试", "行业", "20000101",
                             10, pct, 100 - j, 6])
        self.data = pd.DataFrame(rows, columns=FIELDS)

    def test_later_moves_cannot_change_prior_basket(self):
        original = replay(self.data)
        changed = self.data.copy()
        changed.loc[changed.date.eq("20261202") & changed.code.eq("000002"), "pct_chg"] = 20
        updated = replay(changed)
        self.assertEqual(original.iloc[0]["启动观察名单"], updated.iloc[0]["启动观察名单"])
        self.assertEqual(original.iloc[0]["启动观察"], 0)
        self.assertEqual(updated.iloc[0]["启动观察"], 1)
        self.assertEqual(updated.iloc[0]["候选数"], 2)
        self.assertAlmostEqual(updated.iloc[0]["随机期望"], 2 / 6)
        self.assertEqual(len(updated[updated["周期"] == 3]), 2)

    def test_missing_peer_not_promoted_or_skipped(self):
        data = self.data.drop(index=6)
        result = replay(data)
        self.assertEqual(result.iloc[0]["缺失"], 1)
        self.assertTrue(pd.isna(result.iloc[0]["启动观察"]))
        self.assertEqual(result.iloc[1]["缺失"], 1)
        self.assertEqual(summary(result).iloc[0]["缺失组"], 1)

    def test_no_positive_no_leader(self):
        out = judge(["a", "b"], {"启动观察": ["a"]}, pd.Series({"a": 0, "b": -1}),
                    pd.Series({"a": 1, "b": 2}))
        self.assertEqual(out["启动观察"], 0)
        self.assertEqual(out["随机期望"], 0)

    def test_stale_sector_cannot_replace_frozen_cohort(self):
        self.data.loc[6, "industry"] = "其他行业"
        self.assertEqual(replay(self.data).iloc[0]["领涨股"], "000001")

    def test_deduplication_and_ties(self):
        with self.assertRaises(ValueError):
            replay(pd.concat([self.data, self.data.iloc[:1]]))
        out = judge(["a", "b"], {"启动观察": ["a"]}, pd.Series({"a": 1, "b": 1}),
                    pd.Series({"a": 1, "b": 2}))
        self.assertEqual(out["领涨股"], "b")

    def test_zero_signal_and_bootstrap(self):
        self.data["pct_chg"] = 0
        out = replay(self.data)
        self.assertEqual(out["候选数"].sum(), 0)
        self.assertTrue(summary(out).empty)
        g = pd.DataFrame({"日期": list(range(20)), "启动观察": [1]*20, "基准": [0]*20})
        self.assertEqual(list(paired_interval(g, "基准", 50)), [100., 100.])
