"""Display precomputed group-level tests. No live quotes are requested."""
from pathlib import Path

import pandas as pd
import streamlit as st

SOURCE = "https://github.com/njedu2023-prog/top10-decision/tree/234d0821cd49623752190295a94c290ea30a066f/data/market/raw/2026"


def validation_view():
    st.subheader("启动观察能提前选中行业领涨股吗？")
    st.caption("日线回放  ·  2026-02-27 至 2026-12-11  ·  195 个交易日。行业按当日成分股等权重建，未覆盖概念板块与盘中时点。")
    a, b, c = st.columns(3)
    horizon = a.radio("比较周期", [1, 3], format_func=lambda n: "次日" if n == 1 else "随后 3 日累计", horizontal=True)
    period = b.radio("样本区间", ["全部", "前段", "后段"], horizontal=True)
    age = c.checkbox("额外排除上市前 5 个交易日", value=False)
    suffix = "_age" if age else ""
    stats = pd.read_csv(Path(__file__).with_name(f"validation_stats{suffix}.csv"))
    stats = stats[stats["周期"].eq(horizon) & stats["区间"].eq(period)].copy()
    radar = stats[stats["方法"].eq("启动观察")].iloc[0]
    matched = stats[stats["方法"].eq("限涨幅排名")].iloc[0]
    st.write("收盘后在涨幅前 6 的行业里，每个行业最多选 3 只。若行业中随后涨幅第一且上涨的股票在名单里，该组计一次命中。")
    m1, m2, m3 = st.columns(3)
    m1.metric("名单命中率", f"{radar['命中率%']:.2f}%", help="有候选且行情完整的行业日中，选到第一名的比例。")
    m2.metric("命中组 / 有效组", f"{radar['命中组']:.0f} / {radar['有效组']}")
    m3.metric("单只候选夺冠率", f"{radar['个股第一率%']:.2f}%", help="以候选入选次数为分母，同一股票在不同日期分别计数。")
    st.caption(f"{radar['开始']} 至 {radar['截至']}，扫描 {radar['扫描组']} 组，"
               f"其中 {radar['扫描组']-radar['发出候选']} 组没有候选，"
               f"{radar['缺失组']} 组后续行情不完整。最终纳入 {radar['入选次数']} 次个股入选。")
    diff = matched["雷达减对照(百分点)"]
    st.info(f"与采用相同涨幅上限的简单排名相比，雷达命中率差 {diff:+.2f} 个百分点。"
            f"估计的 95% 区间为 {matched['差值下限']:+.2f} 至 {matched['差值上限']:+.2f} 个百分点。")
    labels = {"启动观察": "雷达 · 启动观察", "涨幅排名": "按涨幅排名（不限涨幅）",
              "限涨幅排名": "相同涨幅上限 · 按涨幅排名", "同条件涨幅排名": "全部筛选条件相同 · 按涨幅排名",
              "综合排名": "雷达综合分（不限涨幅）", "随机期望": "全行业随机抽取的理论期望"}
    stats["方法"] = stats["方法"].map(labels)
    st.dataframe(stats[["方法", "命中组", "命中率%", "个股第一率%", "个股前三率%"]].round(2),
                 hide_index=True, use_container_width=True)
    st.caption("各组抽取数量与启动观察一致。随机命中组为理论期望，可能有小数。前三率只计上涨的前三名。命中不代表能买到或能盈利。")
    with st.expander("数据来源和检验方法"):
        st.markdown(f"[逐日行情和行业名单]({SOURCE}) · [复算代码](https://github.com/zhang20262829-alt/a-share-trading-system/blob/main/radar_validation.py)")
        st.write("使用信号日可交易成分股，随后冻结名单。按下一交易日或未来 3 日复合涨跌幅排名，同涨幅按结束日成交额、代码依次排序。没有个股上涨计未命中。")
        st.write("涨幅上限为估算涨停幅度的七成。综合排名与不限涨幅的对照可选已封板股票。额外排除新股用于检查历史名称缺少 N 或 C 标记的影响。")
        st.write("前段为最初 130 个交易日，后段为最后 65 个交易日。跨段结果只纳入全部。区间按日期分组，连续 5 个有样本的交易日为一块，循环重采样 5000 次。")
        st.write("这是对日线行业领涨的历史检验。未使用真实盘中候选记录，未衡量题材带动性，未模拟成交、排队、费用或滑点。")
    with st.expander("逐日核对候选和领涨股"):
        raw = pd.read_csv(Path(__file__).with_name(f"validation_groups{suffix}.csv"), dtype=str).fillna("")
        selected = raw[raw["周期"].eq(str(horizon)) & raw["候选数"].ne("0") & raw["缺失"].eq("0")]
        if period != "全部":
            selected = selected[selected["区间"].eq(period)]
        selected = selected.sort_values("日期", ascending=False, kind="stable")
        selected = selected[["日期", "结束日", "行业", "成分数", "启动观察名单", "领涨股", "启动观察",
                             "限涨幅排名名单", "涨幅排名名单", "同条件涨幅排名名单", "综合排名名单"]].copy()
        selected["启动观察"] = selected["启动观察"].map({"1.0": "命中", "0.0": "未中", "1": "命中", "0": "未中"})
        selected = selected.rename(columns={"启动观察": "结果"})
        st.caption("领涨股为空表示该组无上涨股票。股票代码用空格分隔。")
        st.dataframe(selected, hide_index=True, use_container_width=True)
        st.download_button("下载当前区间的有效名单", selected.to_csv(index=False).encode("utf-8-sig"),
                           file_name="leader_validation.csv", mime="text/csv")
