import json
import unittest
from types import SimpleNamespace
import pandas as pd
from board_sources import SinaBoards, scan_boards, source_of


class BoardSourcesTests(unittest.TestCase):
    @staticmethod
    def quote(url, **params):
        if "getHQNodeData" not in url:
            return 'var data = {"a":"gn_a,测试,5,10,0.2,2"};'
        return json.dumps([dict(code=str(i).zfill(6), name="测试", trade=10, changepercent=i,
                                amount=i*10000, turnoverratio=2) for i in range(1, 6)])

    def test_automatic_source(self):
        sectors, stocks, notes, source = scan_boards(SimpleNamespace(), "自动", SinaBoards(self.quote))
        self.assertEqual(source, "新浪")
        self.assertEqual(len(sectors), 2)
        self.assertEqual(len(stocks), 10)
        self.assertTrue(stocks["启动观察"].any())
        self.assertTrue(any("切到新浪" in note for note in notes))

    def test_mixed_source_rejected(self):
        with self.assertRaises(ValueError):
            source_of(pd.DataFrame({"行情源": ["新浪", "东方财富"]}))

    def test_incomplete_page_rejected(self):
        d = SinaBoards(self.quote)
        d.labels["行业", "示例"] = ("hy_a", 7)
        with self.assertRaises(ValueError):
            d.stock_board_industry_cons_em("示例")
