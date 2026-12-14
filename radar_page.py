"""Streamlit views for live candidates, same-day follow-up and limit-event research."""
from pathlib import Path

import akshare as ak
import pandas as pd
import streamlit as st

from board_sources import scan_boards, source_of
from radar_scan import attach_pool, compare_scans, scan_groups
from leader_review import prepare_events, summarize_events
from validation_page import validation_view

SOURCE = "https://github.com/DANGNIANQIN/astock-sample-library/tree/26d5d524acc0d601b0f86bcf26c27f655c0d60a0"


@st.cache_data(ttl=60, show_spinner=False)
def load_scan(day, source):
    sectors, stocks, notes, provider = scan_boards(ak, source)
    stocks["行情源"] = provider
    try:
        pool = ak.stock_zt_pool_em(date=day)
        if pool is None or pool.empty:
            notes.append("当日涨停池为空，封板信息未核验。")
        stocks = attach_pool(stocks, pool)
    except Exception as exc:
        notes.append("涨停池未能核验，仍可查看板块排名。" + str(exc)[:100])
        stocks = attach_pool(stocks, None)
    stocks["采集时间"] = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S")
    return sectors, stocks, notes


def show_table(df):
    st.dataframe(df, use_container_width=True, hide_index=True)


def export(df, label, name):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), file_name=name, mime="text/csv")


def live():
    st.caption("各取涨幅前 6 的行业与概念板块，分别筛选启动观察和综合排名。行情缓存 60 秒。")
    source = st.radio("板块行情源", ["自动", "新浪", "东方财富"], horizontal=True)
    if st.button("扫描强势板块", type="primary", key="run_leader_radar"):
        try:
            day = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y%m%d")
            with st.spinner("正在读取行业、概念成分股及今日涨停池…"):
                result = load_scan(day, source)
            old = st.session_state.get("radar_first")
            if old is None or source_of(old) != source_of(result[1]) or old["采集时间"].iat[0][:10] != result[1]["采集时间"].iat[0][:10]:
                st.session_state["radar_first"] = result[1]
            st.session_state["radar_scan"] = result
        except Exception as exc:
            st.error(f"本次扫描失败，若下方有结果则为此前快照。{str(exc)[:240]}")
    if "radar_scan" not in st.session_state:
        st.info("启动观察独立筛选尚未接近涨停的个股。扫描后可下载快照，稍后在「盘中验证」查看同板块排名变化。")
        return
    sectors, stocks, notes = st.session_state["radar_scan"]
    stamp = stocks["采集时间"].iat[0]
    st.caption(f"板块来源 {source_of(stocks)} · 采集完成于北京时间 {stamp}，并非交易所行情时间。休市时可能显示上一交易日数据。")
    for note in notes:
        if "异常" in note or "未能" in note or "为空" in note:
            st.warning(note)
    view = st.radio("候选范围", ["启动观察", "板内前三", "去重总榜", "已核验封板"], horizontal=True)
    if view == "启动观察":
        st.caption("至少 5 只有效成分股，板块上涨且上涨家数占比 ≥ 50%。个股领先 ≥ 2 个百分点，涨幅低于估算涨停幅度的七成，成交额不低于板内中位数，换手 0.5%–20%。每板块最多 3 只，阈值待验证。")
        picks = stocks[stocks["观察排名"].le(3)]
    elif view == "板内前三":
        picks = stocks[stocks["板内排名"].le(3)]
    elif view == "已核验封板":
        st.caption("仅列出涨停池与板块行情价格一致的记录。池外股票可能未覆盖，不能据此判定未涨停。")
        picks = stocks[~stocks["封板核验"].isin(["未核验", "行情不同步"])].drop_duplicates("代码")
    else:
        picks = stocks.drop_duplicates("代码").head(50)
    left, mid, right = st.columns(3)
    left.metric("已扫描板块", len(sectors))
    mid.metric("本组股票（去重）", picks["代码"].nunique())
    right.metric("本组覆盖板块", picks["所属板块"].nunique())
    cols = ["代码", "名称", "所属板块", "板块类型", "板内排名", "涨跌幅", "板块涨幅", "LRI",
            "龙头评分", "封板核验", "首次封板时间", "最后封板时间", "炸板次数", "封单占成交额%",
            "最新价", "换手率", "成交额", "候选阶段", "筛选提示"]
    if picks.empty:
        st.info("本组暂无符合条件的记录。")
    else:
        show_table(picks[[c for c in cols if c in picks]].round(2))
        export(picks, "下载本组候选", "leader_candidates.csv")
    with st.expander("板块强度排名与数据说明"):
        show_table(sectors)
        for note in notes:
            st.write(note)
        st.caption("封单占比取涨停池封板资金除以池内当日成交额。各板块分批获取，可能存在时间差。")
    export(stocks, "下载完整快照供盘中验证", "radar_" + stamp.translate(str.maketrans("", "", "- :")) + ".csv")


def followup():
    st.write("早盘筛出的股票，稍后还排在同一板块前三吗？")
    st.caption("默认对比本次会话当天首次与最新扫描。切换实际行情源时重新开始。至少间隔 5 分钟再点一次扫描。也可以上传同一交易日的完整快照替代其中任意一次。")
    a = st.file_uploader("较早的完整快照（可选）", type="csv", key="radar_start")
    b = st.file_uploader("后一次完整快照（可选）", type="csv", key="radar_end")
    if a is None and "radar_first" not in st.session_state:
        return
    if b is None and "radar_scan" not in st.session_state:
        st.info("请再扫描一次或上传后一次完整快照。")
        return
    try:
        first = pd.read_csv(a, dtype={"代码": str}) if a is not None else st.session_state["radar_first"]
        last = pd.read_csv(b, dtype={"代码": str}) if b is not None else st.session_state["radar_scan"][1]
        if a is None and b is None and pd.Timestamp(last["采集时间"].iat[0]) - pd.Timestamp(first["采集时间"].iat[0]) < pd.Timedelta(minutes=5):
            st.info(f"已保留首次扫描 {first['采集时间'].iat[0]}，等待间隔满 5 分钟后的新扫描。")
            return
        if source_of(first) != source_of(last):
            raise ValueError("两次扫描必须使用相同行情源")
        result = compare_scans(first, last)
        st.caption(f"{first['采集时间'].iat[0]} → {last['采集时间'].iat[0]} · 北京时间")
        show_table(scan_groups(result))
        short = result[result["观察排名"].le(3) | result["板内排名"].le(3)]
        show_table(short[["代码", "名称", "所属板块", "板内排名", "板内排名_后", "LRI", "LRI_后",
                          "可核对", "区间涨幅%", "持续领先", "后续前三"]].round(2))
        st.caption("以早盘入选的股票和板块配对为单位，两组可能重叠。持续领先要求两次 LRI 均 ≥ 2 个百分点。后一次缺席、成交额未增加或价格缺失均列为未核对，不进入比例分母。")
        export(result, "下载逐股核对表", "radar_followup.csv")
    except Exception as exc:
        st.error(f"请核对快照格式和时间。{str(exc)[:150]}")


def history():
    st.write("涨停后，次日的涨幅有多少发生在开盘前？")
    st.caption("仅限主板非 ST、非一字涨停事件。此处未使用雷达候选名单，不能据此判断雷达命中率。")
    mode = st.radio("分组维度", ["板次", "回封", "首封"], horizontal=True)
    with st.expander("导入更多历史记录"):
        st.markdown(f"按[公开样例]({SOURCE})的 live 涨停明细与 sample/limit_pool_sample_15d.csv 格式上传。涨幅用小数表示，0.02 代表 2%。")
        daily = st.file_uploader("涨停明细 CSV", type="csv", key="radar_daily")
        seal = st.file_uploader("封板明细 CSV（可选）", type="csv", key="radar_seal")
    if seal is not None and daily is None:
        st.info("请同时提供对应的涨停明细。")
        return
    if daily is None:
        table = pd.read_csv(Path(__file__).with_name("radar_sample.csv"))
        table = table[table["分组"].eq(mode)].drop(columns="分组").dropna(axis=1, how="all")
        st.caption("2026-10-19 至 12-11 共 40 个交易日。符合条件 2,360 条，12-11 的 50 条无次日结果。板次统计覆盖 39 天，首封和回封仅覆盖匹配到的 14 天。")
        st.markdown(f"[样本来源 © 2026 DANGNIANQIN]({SOURCE}) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · 已筛选并汇总")
    else:
        events = prepare_events(pd.read_csv(daily, dtype=str), pd.read_csv(seal, dtype=str) if seal is not None else None)
        table = summarize_events(events, mode)
        st.caption(f"上传样本 {events.date.min()} 至 {events.date.max()}，筛选后 {len(events)} 条，有效 {events['有效'].sum()} 条。")
        export(events, "下载筛选后的事件", "event_review.csv")
    if table.empty:
        st.info("当前分组无有效记录，首封和回封分组需要匹配的封板明细。")
        return
    show_table(table)
    st.caption("平均开盘、平均收盘和收涨率均以涨停日收盘为基准。开盘至收盘按次日收盘价除以开盘价减一计算。日等权先取每日组内平均，再对各日平均，避免涨停家数多的日期主导结果。")
    st.caption("封板明细按日期、代码、收盘价和板次核对。统计描述价格变化，未模拟排队成交、费用、滑点或实际持仓收益。")
    export(table, "下载分组统计", "event_stats.csv")


def render_radar():
    st.header("A股龙头雷达 V1.1")
    st.caption("评分用于板块内比较，不能换算为上涨概率。")
    for tab, page in zip(st.tabs(["候选扫描", "盘中验证", "涨停复盘", "准确率验证"]),
                         [live, followup, history, validation_view]):
        with tab:
            try:
                page()
            except Exception as exc:
                st.error(f"当前模块数据无法显示，请检查输入。{str(exc)[:180]}")
