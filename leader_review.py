"""Event study on point-in-time limit pools. No synthetic trades or order fills."""
from __future__ import annotations

import pandas as pd
import numpy as np

KEY = ["date", "code"]
FIELDS = KEY + ["board", "is_st", "is_one_word", "streak", "close_raw",
                "next_open_gap", "next_close_pct", "next_is_limit"]
SEAL = {"交易日": "date", "代码": "code", "开板次数(空=未开板)": "opens",
        "首封时刻": "first", "收盘价": "seal_close", "连板天数": "height"}


def _keys(df):
    d = df.copy()
    d["date"] = pd.to_datetime(d.date.astype(str), errors="coerce").dt.strftime("%Y-%m-%d")
    d["code"] = d.code.astype(str).str.strip().str.zfill(6)
    if d.date.isna().any() or not d.code.str.fullmatch(r"\d{6}").all():
        raise ValueError("交易日或证券代码无效")
    if d.duplicated(KEY).any():
        raise ValueError("同一交易日存在重复证券代码，请核对数据")
    return d


def prepare_events(daily, seals=None):
    """Use only event-day data for grouping. Missing follow-up never counts as a loss."""
    missing = set(FIELDS) - set(daily)
    if missing:
        raise ValueError("涨停明细缺少 " + ", ".join(sorted(missing)))
    d = _keys(daily[FIELDS])
    for c in FIELDS[4:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    main = d.board.eq("MAIN") & d.is_st.astype(str).str.lower().isin(["false", "0"])
    d = d[main & d.is_one_word.eq(0) & d.streak.ge(1) & d.close_raw.gt(0)].copy()
    if d.empty:
        raise ValueError("没有可用的非 ST、非一字板主板样本")
    d["板次"] = np.select([d.streak.eq(1), d.streak.eq(2)], ["首板", "二板"], default="三板及以上")
    d["封板情况"] = "缺记录"
    d["首封时间"] = pd.NA
    if seals is not None:
        if not set(SEAL).issubset(seals):
            raise ValueError("封板表缺少 " + "、".join(sorted(set(SEAL) - set(seals))))
        s = _keys(seals[list(SEAL)].rename(columns=SEAL))
        # Only in this specific source schema is a blank explicitly defined as zero.
        s["opens"] = pd.to_numeric(s.opens.fillna(0), errors="coerce")
        d = d.merge(s, on=KEY, how="left", validate="1:1")
        match = (pd.to_numeric(d.seal_close, errors="coerce").sub(d.close_raw).abs().lt(.005)
                 & pd.to_numeric(d.height, errors="coerce").eq(d.streak))
        d.loc[match & d.opens.eq(0), "封板情况"] = "未开板"
        d.loc[match & d.opens.gt(0), "封板情况"] = "炸板回封"
        d["首封时间"] = d["first"].where(match & d["first"].astype(str).str.fullmatch(r"\d\d:\d\d"))
    # Exclude zero-price sentinels, unlabelled rows and implausible main-board ratios.
    valid = (d.next_open_gap.between(-.15, .15) & d.next_close_pct.between(-.15, .15)
             & d.next_is_limit.isin([0, 1]))
    d["有效"] = valid
    d["次日开盘%"] = d.next_open_gap.where(valid) * 100
    d["次日收盘%"] = d.next_close_pct.where(valid) * 100
    d["次日开盘至收盘%"] = ((1 + d.next_close_pct) / (1 + d.next_open_gap.where(valid)) - 1) * 100
    d["次日涨停"] = d.next_is_limit.where(valid)
    return d[KEY + ["板次", "封板情况", "首封时间", "有效", "次日开盘%", "次日收盘%",
                    "次日开盘至收盘%", "次日涨停"]].sort_values(KEY).reset_index(drop=True)


def summarize_events(events, mode="板次"):
    d = events[events["有效"]].copy()
    keys = ["板次"]
    if mode == "回封":
        d = d[d["封板情况"].ne("缺记录")]
        keys.append("封板情况")
    elif mode == "首封":
        d = d.dropna(subset=["首封时间"])
        d["首封时段"] = np.where(d["首封时间"] < "10:00", "10点前", "10点起")
        keys.append("首封时段")
    elif mode != "板次":
        raise ValueError("未知分组")
    rows = []
    for labels, group in d.groupby(keys, sort=False):
        labels = labels if isinstance(labels, tuple) else (labels,)
        rows.append({**dict(zip(keys, labels)), "天数": group.date.nunique(),
                     "样本数": len(group), "平均开盘%": group["次日开盘%"].mean(),
                     "平均收盘%": group["次日收盘%"].mean(),
                     "收盘中位%": group["次日收盘%"].median(),
                     "收涨率%": group["次日收盘%"].gt(0).mean() * 100,
                     "再涨停率%": group["次日涨停"].mean() * 100,
                     "开盘至收盘%": group["次日开盘至收盘%"].mean(),
                     "日等权开盘至收盘%": group.groupby("date")["次日开盘至收盘%"].mean().mean()})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(keys, key=lambda s: s.map(
        {"首板": 1, "二板": 2, "三板及以上": 3}) if s.name == "板次" else s).round(2).reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="汇总涨停事件，输出匿名统计表")
    parser.add_argument("daily")
    parser.add_argument("seals")
    args = parser.parse_args()
    data = prepare_events(pd.read_csv(args.daily, dtype=str), pd.read_csv(args.seals, dtype=str))
    print("主板非 ST 非一字板总数、有效数", len(data), data["有效"].sum())
    parts = []
    for mode in ("板次", "回封", "首封"):
        table = summarize_events(data, mode)
        print(table.to_string(index=False))
        parts.append(table.assign(分组=mode))
    pd.concat(parts, ignore_index=True).to_csv(Path(__file__).with_name("radar_sample.csv"), index=False)
