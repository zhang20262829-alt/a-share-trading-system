"""A股龙头雷达：板块强度、相对强度与龙头候选评分。

注意：评分是横截面筛选工具，不是上涨概率。数据来自 AkShare 公开接口，
接口字段或可用性变化时会给出明确错误；本模块不生成虚构的盘口/封单数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
        errors="coerce",
    )


def normalize_spot(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("全市场实时行情为空")
    mapping = {
        "代码": ["代码", "证券代码", "symbol"],
        "名称": ["名称", "证券简称", "name"],
        "最新价": ["最新价", "最新", "现价", "price"],
        "涨跌幅": ["涨跌幅", "涨幅", "pct_chg"],
        "成交额": ["成交额", "成交金额", "amount"],
        "换手率": ["换手率", "turnover"],
    }
    out = pd.DataFrame(index=raw.index)
    for target, candidates in mapping.items():
        source = _pick_column(raw, candidates)
        if source is not None:
            out[target] = raw[source]
    required = ["代码", "名称", "涨跌幅", "成交额"]
    missing = [x for x in required if x not in out.columns]
    if missing:
        raise ValueError("全市场行情缺少字段：" + "、".join(missing))
    out["代码"] = out["代码"].astype(str).str.strip().str.zfill(6)
    out["名称"] = out["名称"].astype(str)
    for col in ["最新价", "涨跌幅", "成交额", "换手率"]:
        if col in out:
            out[col] = _numeric(out[col])
        else:
            out[col] = np.nan
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["涨跌幅", "成交额"])
    out = out[out["代码"].str.fullmatch(r"\d{6}") & out["成交额"].gt(0)]
    out = out[~out["名称"].str.contains(r"退|ST|^[NC]", case=False, na=False)]
    out = out.drop_duplicates("代码").reset_index(drop=True)
    return out


def normalize_boards(raw: pd.DataFrame, board_type: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["板块", "板块涨幅", "板块类型"])
    name_col = _pick_column(raw, ["板块名称", "名称", "板块", "name"])
    pct_col = _pick_column(raw, ["涨跌幅", "涨幅", "板块涨跌幅", "pct_chg"])
    if name_col is None or pct_col is None:
        raise ValueError(f"{board_type}板块行情缺少名称或涨跌幅字段")
    out = pd.DataFrame({
        "板块": raw[name_col].astype(str),
        "板块涨幅": _numeric(raw[pct_col]),
        "板块类型": board_type,
    })
    out = out.dropna(subset=["板块涨幅"]).drop_duplicates("板块")
    return out


def _limit_pct(code: str, name: str) -> float:
    if "ST" in str(name).upper():
        return 5.0
    code = str(code).zfill(6)
    if code.startswith(("300", "301", "688", "689")):
        return 20.0
    if code.startswith(("4", "8", "92")):
        return 30.0
    return 10.0


def _percentile_score(values: pd.Series) -> pd.Series:
    if len(values) <= 1:
        return pd.Series(50.0, index=values.index)
    return values.rank(pct=True, method="average").fillna(0) * 100


def score_board_members(members: pd.DataFrame, board_name: str, board_pct: float) -> pd.DataFrame:
    """对一个板块内成分股评分；分数用于排序，不解释为概率。"""
    d = normalize_spot(members)
    if d.empty:
        return d
    d["所属板块"] = board_name
    d["板块涨幅"] = float(board_pct)
    d["LRI"] = d["涨跌幅"] - d["板块涨幅"]
    d["涨停阈值"] = [_limit_pct(c, n) for c, n in zip(d["代码"], d["名称"])]
    d["接近涨停"] = d["涨跌幅"] >= d["涨停阈值"] - 0.5
    d["上涨"] = d["涨跌幅"] > 0
    breadth = float(d["上涨"].mean() * 100) if len(d) else 0.0
    d["板块上涨比例"] = breadth

    # 同板块横截面排名不含时间信息。
    d["涨幅排名分"] = _percentile_score(d["涨跌幅"]) * 0.20
    lri_scaled = ((d["LRI"].clip(-5, 8) + 5) / 13 * 100).clip(0, 100)
    d["相对强度分"] = lri_scaled * 0.20
    d["成交活跃分"] = _percentile_score(np.log1p(d["成交额"].clip(lower=0))) * 0.15
    d["涨停表现分"] = np.where(d["接近涨停"], 20.0, np.where(d["涨跌幅"] >= 7, 12.0, 0.0))
    turnover = d["换手率"].fillna(0)
    turnover_score = np.where(
        turnover.between(2, 20), 100,
        np.where(turnover.between(0.5, 30), 65, 25)
    )
    d["换手质量分"] = turnover_score * 0.10
    d["板块共振分"] = np.clip(breadth, 0, 100) * 0.15
    score_cols = ["涨幅排名分", "相对强度分", "成交活跃分", "涨停表现分", "换手质量分", "板块共振分"]
    d["龙头评分"] = d[score_cols].sum(axis=1).round(1)
    d["候选阶段"] = np.select(
        [
            d["接近涨停"] & (d["LRI"] > 1),
            (d["涨跌幅"] >= 5) & (d["LRI"] > 1),
            (d["涨跌幅"] > 0) & (d["LRI"] > 0),
        ],
        ["涨停进攻", "强势启动", "潜在领先"],
        default="暂未领先",
    )
    d["筛选提示"] = np.select(
        [
            d["接近涨停"] & (d["LRI"] > 1) & (breadth >= 50),
            d["涨跌幅"] < 0,
            d["LRI"] > 2,
        ],
        ["板块共振，仍需核验封板与流动性", "个股下跌，暂不列为优先候选", "相对板块走强，等待持续性确认"],
        default="观察，不构成买入信号",
    )
    d["启动观察"] = (
        (len(d) >= 5) & (board_pct > 0) & (breadth >= 50) & d["最新价"].gt(0)
        & d["LRI"].ge(2) & d["涨跌幅"].lt(d["涨停阈值"] * 0.7)
        & d["换手率"].between(0.5, 20) & d["成交额"].ge(d["成交额"].median())
    )
    return d.sort_values(["龙头评分", "LRI", "成交额", "代码"], ascending=[False, False, False, True])


def build_leader_radar(ak_module, top_industry: int = 6, top_concept: int = 6):
    """抓取实时板块和成分股行情，返回(板块排名, 龙头候选, 数据说明)。"""
    board_frames = []
    errors = []

    for board_type, getter, limit in [
        ("行业", ak_module.stock_board_industry_name_em, top_industry),
        ("概念", ak_module.stock_board_concept_name_em, top_concept),
    ]:
        try:
            boards = normalize_boards(getter(), board_type)
            boards = boards.sort_values("板块涨幅", ascending=False).head(limit)
            board_frames.append(boards)
        except Exception as exc:
            errors.append(f"{board_type}板块列表获取失败：{str(exc)[:160]}")

    if not board_frames:
        raise RuntimeError("行业和概念板块数据均不可用。" + "；".join(errors))

    selected = pd.concat(board_frames, ignore_index=True).drop_duplicates(["板块类型", "板块"])
    candidate_frames = []
    sector_rows = []

    for _, board in selected.iterrows():
        name, board_type, board_pct = str(board["板块"]), str(board["板块类型"]), float(board["板块涨幅"])
        try:
            if board_type == "行业":
                raw_members = ak_module.stock_board_industry_cons_em(symbol=name)
            else:
                raw_members = ak_module.stock_board_concept_cons_em(symbol=name)
            members = normalize_spot(raw_members)
            if members.empty:
                continue
            members["所属板块"] = name
            members["板块类型"] = board_type
            members["板块涨幅"] = board_pct
            scored = score_board_members(members, name, board_pct)
            scored["板块类型"] = board_type
            scored["板内排名"] = range(1, len(scored) + 1)
            scored["观察排名"] = scored["启动观察"].cumsum().where(scored["启动观察"])
            candidate_frames.append(scored)
            up_ratio = float((members["涨跌幅"] > 0).mean() * 100)
            limit_count = int(sum(
                row["涨跌幅"] >= _limit_pct(row["代码"], row["名称"]) - 0.5
                for _, row in members.iterrows()
            ))
            sector_rows.append({
                "板块": name, "板块类型": board_type, "板块涨幅(%)": round(board_pct, 2),
                "上涨比例(%)": round(up_ratio, 1), "涨停/近涨停数": limit_count,
                "成分股数": len(members),
                "板块强度分": round(
                    min(100, max(0, (board_pct + 3) / 12 * 45 + up_ratio * 0.35 + min(limit_count, 8) * 2.5)), 1
                ),
            })
        except Exception as exc:
            errors.append(f"{board_type}「{name}」成分股获取失败：{str(exc)[:120]}")

    if not candidate_frames:
        raise RuntimeError("已取得板块列表，但未能取得任何板块成分股。" + "；".join(errors))

    candidates = pd.concat(candidate_frames, ignore_index=True)
    candidates = candidates.sort_values(
        ["龙头评分", "LRI", "成交额", "代码"], ascending=[False, False, False, True]
    ).reset_index(drop=True)
    sectors = pd.DataFrame(sector_rows)
    if not sectors.empty:
        sectors = sectors.sort_values(["板块强度分", "板块涨幅(%)"], ascending=False).reset_index(drop=True)
    notes = [
        "评分是当日横截面排序工具，不是上涨概率，也不是自动买入信号。",
        "数据来自 AkShare 公开行情接口；行情可能延迟，板块成分股以接口当前返回为准。",
        "剔除零成交及名称含 ST、退或以 N、C 开头的证券。涨幅排名分衡量当前涨幅，不能推断谁先启动。",
        "LRI 为个股涨幅减接口板块涨幅（百分点）。封板信息单独展示，未计入评分。",
        "涨停阈值按常见板块规则估算；ST、上市初期及特殊交易状态可能存在例外。",
    ]
    if errors:
        notes.append("部分接口异常：" + "；".join(errors[:8]))
    return sectors, candidates, notes


MATCH = ["板块类型", "所属板块", "代码"]


def attach_pool(candidates, pool):
    """Keep estimates separate from current pool observations. Do not assume missing = zero."""
    d = candidates.copy()
    d["封板核验"] = "未核验"
    if pool is None or pool.empty:
        return d
    cols = ["代码", "最新价", "连板数", "首次封板时间", "最后封板时间", "炸板次数", "封板资金", "成交额"]
    p = pool[cols].copy()
    p["代码"] = p["代码"].astype(str).str.zfill(6)
    for col in ("最新价", "连板数", "炸板次数", "封板资金", "成交额"):
        p[col] = _numeric(p[col])
    for col in ("首次封板时间", "最后封板时间"):
        raw = p[col].astype(str).str.replace(":", "", regex=False).str.zfill(6)
        p[col] = pd.to_datetime(raw, format="%H%M%S", errors="coerce").dt.strftime("%H:%M:%S")
    p["封单占成交额%"] = (100 * p["封板资金"] / p["成交额"].where(p["成交额"].gt(0))).round(2)
    p = p.drop(columns=["成交额"]).rename(columns={"最新价": "池内价格"})
    d = d.merge(p, how="left", on="代码", validate="m:1")
    ok = d["最新价"].sub(d["池内价格"]).abs().lt(.005) & d["连板数"].ge(1)
    d.loc[d["池内价格"].notna() & ~ok, "封板核验"] = "行情不同步"
    d.loc[~ok, p.columns.drop("代码")] = np.nan
    d.loc[ok, "封板核验"] = d.loc[ok, "连板数"].astype(int).astype(str) + "连板"
    d.loc[ok & d["连板数"].eq(1), "封板核验"] = "首板"
    d.loc[ok & d["连板数"].eq(2), "封板核验"] = "二板"
    d.loc[ok & d["炸板次数"].gt(0), "封板核验"] += " · 炸板回封"
    d.loc[ok, "启动观察"] = False
    d["观察排名"] = d.groupby(MATCH[:2])["启动观察"].cumsum().where(d["启动观察"])
    return d.drop(columns="池内价格")


def compare_scans(earlier, later):
    """Freeze earlier picks; later membership changes must not silently drop failures."""
    cols = MATCH + ["采集时间", "名称", "LRI", "成交额", "最新价", "板内排名", "观察排名"]
    a, b = earlier[cols].copy(), later[cols].copy()
    for frame in (a, b):
        if frame.empty or frame["采集时间"].nunique(dropna=False) != 1:
            raise ValueError("每份快照必须来自一次扫描")
        for col in cols[5:]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    start, end = (pd.Timestamp(f["采集时间"].iat[0]) for f in (a, b))
    if pd.isna(start) or pd.isna(end) or start.date() != end.date() or end - start < pd.Timedelta(minutes=5):
        raise ValueError("请按先后顺序使用同一天且间隔至少 5 分钟的快照")
    out = a.merge(b.drop(columns=["名称"]), on=MATCH, how="left", suffixes=("", "_后"), validate="1:1")
    valid = (out["成交额_后"].gt(out["成交额"]) & out["最新价"].gt(0)
             & out["最新价_后"].gt(0) & out["LRI_后"].notna() & out["板内排名_后"].gt(0))
    out["可核对"] = valid
    out["区间涨幅%"] = ((out["最新价_后"] / out["最新价"].where(valid) - 1) * 100).round(2)
    out["持续领先"] = (out["LRI"].ge(2) & out["LRI_后"].ge(2)).astype("boolean").where(valid)
    out["后续前三"] = out["板内排名_后"].le(3).astype("boolean").where(valid)
    return out


def scan_groups(comparison):
    rows = []
    for name, selector in [("启动观察前三", comparison["观察排名"].le(3)),
                           ("综合排名前三", comparison["板内排名"].le(3))]:
        picks = comparison[selector]
        valid = picks[picks["可核对"]]
        rows.append({"原始分组": name, "候选数": len(picks), "可核对": len(valid),
                     "未核对": len(picks) - len(valid),
                     "后续前三占比%": valid["后续前三"].astype(float).mean() * 100,
                     "持续领先占比%": valid["持续领先"].astype(float).mean() * 100,
                     "平均区间涨幅%": valid["区间涨幅%"].mean()})
    return pd.DataFrame(rows).round(2)
