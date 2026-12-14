"""Fallback board provider. Keep each scan's sectors on a single taxonomy."""
import json
from urllib.request import Request, urlopen
from urllib.parse import urlencode

import pandas as pd

from radar_scan import build_leader_radar


def _fetch(url, **params):
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"Referer": "https://finance.sina.com.cn/stock/sl/",
                                    "User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=7) as response:
        payload = response.read(4_000_000)
    try:
        return payload.decode("utf8")
    except UnicodeDecodeError:
        return payload.decode("gb18030")


class SinaBoards:
    """Read Sina's HTTPS board lists and paginated quotes. Reject incomplete pages."""

    def __init__(self, fetch=_fetch):
        self.fetch = fetch
        self.labels = {}

    def _list(self, kind, raw):
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        rows = []
        for value in data.values():
            fields = value.split(",")
            if len(fields) < 6:
                continue
            label, name, count = fields[:3]
            if int(count) > 0:
                self.labels[kind, name] = (label, int(count))
                rows.append({"板块": name, "涨跌幅": fields[5]})
        return pd.DataFrame(rows)

    def stock_board_industry_name_em(self):
        return self._list("行业", self.fetch("https://vip.stock.finance.sina.com.cn/q/view/newSinaHy.php"))

    def stock_board_concept_name_em(self):
        return self._list("概念", self.fetch("https://money.finance.sina.com.cn/q/view/newFLJK.php", param="class"))

    def _members(self, kind, name):
        label, count = self.labels[kind, name]
        rows = []
        for page in range(1, (count + 79) // 80 + 1):
            payload = self.fetch(
                "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
                page=page, num=80, sort="symbol", asc=1, node=label, symbol="", _s_r_a="page")
            batch = json.loads(payload)
            if not isinstance(batch, list):
                raise ValueError("新浪成分股分页无效")
            rows.extend(batch)
        df = pd.DataFrame(rows)
        if "code" not in df or df["code"].nunique() < count:
            raise ValueError("成分股返回不全")
        return df.rename(columns={"code": "代码", "name": "名称", "trade": "最新价",
                                  "changepercent": "涨跌幅", "amount": "成交额", "turnoverratio": "换手率"})

    def stock_board_industry_cons_em(self, symbol):
        return self._members("行业", symbol)

    def stock_board_concept_cons_em(self, symbol):
        return self._members("概念", symbol)


def scan_boards(ak, source, backup=None):
    if source != "新浪":
        try:
            result = build_leader_radar(ak)
            return (*result, "东方财富")
        except Exception:
            if source == "东方财富":
                raise
    sectors, stocks, notes = build_leader_radar(backup or SinaBoards())
    notes = [n for n in notes if not n.startswith("数据来自 AkShare")]
    notes.append("板块与成分取自新浪，可能延迟。封板另取东方财富涨停池。")
    if source == "自动":
        notes.append("东方财富板块接口异常，已切到新浪。")
    return sectors, stocks, notes, "新浪"


def source_of(df):
    if "行情源" not in df:
        return "东方财富"
    if df["行情源"].nunique(dropna=False) != 1:
        raise ValueError("一份快照只能包含一个行情源")
    return df["行情源"].iat[0]
