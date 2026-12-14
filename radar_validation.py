"""Reproduce a close-to-close proxy of the V1.1 watchlist on dated industry panels.

Input is a directory of the archived YYYYMMDD folders (see README), not today's members.
No network, orders, signal tuning or calls to the Streamlit app.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from radar_scan import score_board_members

FIELDS = ["date", "code", "name", "industry", "list_date", "close", "pct_chg", "amount", "turnover"]
STRATEGIES = ["启动观察", "涨幅排名", "限涨幅排名", "同条件涨幅排名", "综合排名", "随机期望"]
HORIZONS = (1, 3)


def load_session(folder):
    def get(stem):
        frame = pd.read_csv(folder / (stem + ".csv"), encoding="utf-8-sig", dtype=str)
        if "trade_date" in frame and not frame["trade_date"].eq(folder.name).all():
            raise ValueError(f"{folder.name} 日期不匹配")
        return frame
    quotes = get("daily")
    joined = (quotes.merge(get("daily_basic")[["ts_code", "turnover_rate"]], on="ts_code",
                           how="left", validate="1:1")
              .merge(get("stock_basic")[["ts_code", "name", "industry", "list_date"]],
                     on="ts_code", how="left", validate="1:1"))
    joined["code"] = joined.ts_code.str[:6]
    return joined.rename(columns={"trade_date": "date", "turnover_rate": "turnover"})[FIELDS]


def clean_panel(panel):
    df = panel[FIELDS].copy()
    df["code"] = df.code.astype(str).str.zfill(6)
    df["date"] = df.date.astype(str)
    if df.duplicated(["date", "code"]).any() or not df.code.str.fullmatch(r"\d{6}").all():
        raise ValueError("重复或无效代码")
    for c in ("close", "pct_chg", "amount", "turnover"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    if df.pct_chg.le(-100).any():
        raise ValueError("无效收益率")
    return df


def select_groups(session):
    """Rank from a single day's features only. The forward price panel is never passed here."""
    mask = (session.close.gt(0) & session.amount.gt(0) & session.pct_chg.notna()
            & session.industry.notna() & session.name.notna()
            & ~session.name.str.contains(r"退|ST|^[NC]", case=False, na=True))
    members = session.loc[mask].sort_values("code")
    means = members.groupby("industry", sort=True).pct_chg.mean().sort_values(ascending=False, kind="stable")
    for industry, avg in means.head(6).items():
        raw = members[members.industry.eq(industry)].rename(columns={
            "code": "代码", "name": "名称", "close": "最新价", "pct_chg": "涨跌幅",
            "amount": "成交额", "turnover": "换手率"})
        ranked = score_board_members(raw, industry, avg)
        watch = ranked[ranked["启动观察"]].head(3)
        k = len(watch)
        movers = ranked.sort_values(["涨跌幅", "成交额", "代码"], ascending=[False, False, True])
        below_cap = movers["涨跌幅"].lt(movers["涨停阈值"] * .7)
        yield industry, ranked["代码"].tolist(), {
            "启动观察": watch["代码"].tolist(), "涨幅排名": movers["代码"].head(k).tolist(),
            "限涨幅排名": movers.loc[below_cap, "代码"].head(k).tolist(),
            "同条件涨幅排名": movers.loc[movers["启动观察"], "代码"].head(k).tolist(),
            "综合排名": ranked["代码"].head(k).tolist()}


def judge(codes, picks, returns, amounts):
    """A stock must be up to be a leader. Same signal-day universe for all methods."""
    future = returns.reindex(codes)
    missing = int(future.isna().sum())
    n = len(codes)
    k = len(picks["启动观察"])
    result = {"成分数": n, "候选数": k, "缺失": missing}
    if missing:
        # Never label a candidate a winner just because a stronger peer went missing.
        return result
    valid = pd.DataFrame({"收益": future, "成交额": amounts.reindex(codes)})
    valid["证券"] = valid.index
    winners = valid[valid["收益"].gt(0)].sort_values(
        ["收益", "成交额", "证券"], ascending=[False, False, True]).index.tolist()
    result["领涨股"] = winners[0] if winners else ""
    for method, basket in picks.items():
        if len(basket) != k or len(set(basket)) != k or not set(basket).issubset(codes):
            raise ValueError("对照组数量或范围不一致")
        result[method] = int(bool(winners) and winners[0] in basket)
        result[method + "前三数"] = len(set(basket).intersection(winners[:3]))
    result["随机期望"] = k / n if winners else 0.
    result["随机期望前三数"] = k * min(len(winners), 3) / n
    return result


def replay(raw, horizons=HORIZONS, age_filter=False):
    panel = clean_panel(raw)
    days = sorted(panel.date.unique())
    if len(days) <= max(horizons):
        raise ValueError("交易日不足")
    pct = panel.pivot(index="date", columns="code", values="pct_chg")
    money = panel.pivot(index="date", columns="code", values="amount")
    # Shift the entire calendar, never the next available quote of a suspended stock.
    pct = pct.where(money.gt(0))
    forward = {}
    for h in horizons:
        path = 1 + pct.shift(-1) / 100
        for step in range(2, h + 1):
            path = path * (1 + pct.shift(-step) / 100)
        forward[h] = (path - 1).round(10)
    rows = []
    by_day = panel.groupby("date", sort=True)
    for i, day in enumerate(days[:-1]):
        session = by_day.get_group(day)
        if age_filter:
            # The archive starts 2026-02-27. The only listing in its preceding
            # four exchange days was 2026-02-26.
            since = days[i - 4] if i >= 4 else ("20260226" if i < 4 and days[0] == "20260227" else days[0])
            session = session[session.list_date.astype(str).lt(since)]
        for sector, universe, picks in select_groups(session):
            for h in horizons:
                if i + h >= len(days):
                    continue
                end = days[i + h]
                sample = "后段" if i >= len(days) - len(days) // 3 else "前段"
                if sample == "前段" and i + h >= len(days) - len(days) // 3:
                    sample = "跨段"
                rows.append({"日期": day, "结束日": end, "周期": h, "行业": sector, "区间": sample,
                             **{name + "名单": " ".join(codes) for name, codes in picks.items()},
                             **judge(universe, picks, forward[h].loc[day], money.loc[end])})
    return pd.DataFrame(rows)


def paired_interval(g, baseline, repeats=5000):
    """Circular moving-block resampling of paired industry hits; keep dates clustered."""
    per_day = (g.assign(delta=g["启动观察"] - g[baseline])
               .groupby("日期").delta.agg(["sum", "count"]).to_numpy())
    n = len(per_day)
    if n < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(20261214)
    start = rng.integers(0, n, size=(repeats, (n + 4) // 5, 1))
    indices = ((start + np.arange(5)) % n).reshape(repeats, -1)[:, :n]
    samples = per_day[indices].sum(axis=1)
    return np.quantile(100 * samples[:, 0] / samples[:, 1], [0.025, 0.975])


def summary(results):
    rows = []
    for h, panel in results.groupby("周期"):
        for period in ("全部", "前段", "后段"):
            p = panel if period == "全部" else panel[panel["区间"].eq(period)]
            active = p[p["候选数"].gt(0)]
            g = active[active["缺失"].eq(0)]
            if g.empty:
                continue
            for method in STRATEGIES:
                low, high = paired_interval(g, method) if method != "启动观察" else (np.nan, np.nan)
                rows.append({"周期": h, "区间": period, "方法": method, "开始": p["日期"].min(),
                             "截至": p["结束日"].max(), "扫描组": len(p), "发出候选": len(active),
                             "缺失组": len(active) - len(g), "有效组": len(g), "入选次数": g["候选数"].sum(),
                             "命中组": g[method].sum(), "命中率%": g[method].mean() * 100,
                             "个股第一率%": g[method].sum() / g["候选数"].sum() * 100,
                             "个股前三率%": g[method + "前三数"].sum() / g["候选数"].sum() * 100,
                             "雷达减对照(百分点)": 100 * (g["启动观察"] - g[method]).mean(),
                             "差值下限": low, "差值上限": high})
    return pd.DataFrame(rows).round(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="按交易日分目录的行情，或合并后的 CSV 文件")
    parser.add_argument("--age-filter", action="store_true", help="敏感性检查：额外排除上市前五个交易日")
    args = parser.parse_args()
    if args.source.is_file():
        panel = pd.read_csv(args.source, dtype=str)
    else:
        panel = pd.concat([load_session(p) for p in sorted(args.source.iterdir())
                           if p.is_dir() and p.name.isdigit() and len(p.name) == 8], ignore_index=True)
    results = replay(panel, age_filter=args.age_filter)
    stats = summary(results)
    suffix = "_age" if args.age_filter else ""
    for name, table in [("validation_groups", results), ("validation_stats", stats)]:
        table.to_csv(Path(__file__).with_name(name + suffix + ".csv"), index=False, encoding="utf-8-sig")
    print(stats.to_string(index=False))
