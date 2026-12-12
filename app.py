import math
import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak

st.set_page_config(page_title="A股智能分析系统", page_icon="📈", layout="wide")
st.title("📈 A股智能分析系统")
st.caption("趋势跟随 · 稳健波段 · 风险优先｜研究辅助工具，不构成投资建议")

with st.sidebar:
    st.header("交易体系参数")
    capital = st.number_input("账户本金（元）", min_value=100.0, value=5000.0, step=500.0)
    max_account_loss = st.number_input("账户最大可接受亏损（元）", min_value=10.0, value=500.0, step=10.0)
    risk_per_trade = st.number_input("单笔计划风险（元）", min_value=1.0, value=100.0, step=5.0)
    reward_risk = st.number_input("目标盈亏比", min_value=1.0, value=2.5, step=0.5)
    max_holding = st.number_input("最长持仓（交易日）", min_value=1, value=15, step=1)

asset_type = st.radio("资产类型", ["A股", "ETF"], horizontal=True)
symbol = st.text_input("证券代码", value="600519" if asset_type == "A股" else "510300").strip()
adjust = st.selectbox("复权方式（A股）", ["不复权", "前复权", "后复权"], index=1) if asset_type == "A股" else "不复权"
adjust_map = {"不复权": "", "前复权": "qfq", "后复权": "hfq"}

@st.cache_data(ttl=900, show_spinner=False)
def load_history(kind: str, code: str, adj: str):
    if kind == "A股":
        # AkShare 1.20.46 起，A股历史行情接口更名为 stock_zh_a_hist_em
        df = ak.stock_zh_a_hist_em(symbol=code, period="daily",
                                   start_date="20230101",
                                   end_date=pd.Timestamp.today().strftime("%Y%m%d"),
                                   adjust=adj)
    else:
        df = ak.fund_etf_hist_em(symbol=code, period="daily", start_date="20230101",
                                 end_date=pd.Timestamp.today().strftime("%Y%m%d"), adjust="")
    if df is None or df.empty:
        raise ValueError("没有获取到行情数据，请检查代码或稍后重试。")
    df = df.rename(columns={"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low",
                            "成交量":"volume","成交额":"amount","振幅":"amplitude","换手率":"turnover"})
    required = ["date","open","close","high","low"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("行情字段不完整：" + ", ".join(missing))
    for c in ["open","close","high","low","volume","amount","amplitude","turnover"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close","high","low"]).sort_values("date").reset_index(drop=True)
    return df

if st.button("获取行情并分析", type="primary"):
    try:
        with st.spinner("正在获取公开行情数据…"):
            data = load_history(asset_type, symbol, adjust_map.get(adjust, ""))
        if len(data) < 20:
            st.warning("历史数据不足20个交易日，部分指标可能无法计算。")
        data["MA20"] = data["close"].rolling(20).mean()
        data["MA60"] = data["close"].rolling(60).mean()
        delta = data["close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        data["RSI14"] = 100 - (100 / (1 + rs))
        prev_close = data["close"].shift(1)
        tr = pd.concat([(data["high"]-data["low"]),
                        (data["high"]-prev_close).abs(),
                        (data["low"]-prev_close).abs()], axis=1).max(axis=1)
        data["ATR14"] = tr.rolling(14).mean()
        last = data.iloc[-1]
        price = float(last["close"])
        atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else price * 0.03
        stop_price = max(0.01, price - 2 * atr)
        risk_per_share = max(0.01, price - stop_price)
        shares = int(risk_per_trade / risk_per_share)
        if asset_type == "A股":
            shares = (shares // 100) * 100
        shares = max(0, shares)
        invest = shares * price
        stop_loss = shares * risk_per_share
        target_price = price + risk_per_share * reward_risk

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("最新收盘价", f"{price:.3f}")
        c2.metric("MA20", f"{last['MA20']:.3f}" if pd.notna(last["MA20"]) else "数据不足")
        c3.metric("MA60", f"{last['MA60']:.3f}" if pd.notna(last["MA60"]) else "数据不足")
        c4.metric("RSI(14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "数据不足")

        st.subheader("趋势与行情")
        st.line_chart(data.set_index("date")[["close","MA20","MA60"]].tail(120))
        st.dataframe(data.tail(10), use_container_width=True, hide_index=True)

        st.subheader("风险预算测算（按最新收盘价示例）")
        a,b,c,d = st.columns(4)
        a.metric("参考止损价", f"{stop_price:.3f}")
        b.metric("建议股数", f"{shares:,}")
        c.metric("预计投入", f"¥{invest:,.2f}")
        d.metric("计划止损金额", f"¥{stop_loss:,.2f}")
        st.metric(f"目标价（盈亏比 1:{reward_risk:g}）", f"{target_price:.3f}")
        if shares == 0:
            st.warning("按当前单笔风险预算和止损距离，无法买入一个最小交易单位。不要为了凑整而突破风险上限。")
        if stop_loss > risk_per_trade + 0.01:
            st.warning("测算风险超过单笔预算，请减少仓位或重新评估止损。")
        if invest > capital:
            st.warning("按此股数计算的投入超过账户本金，请降低股数。")

        st.subheader("盘中入场过滤（需手动填写实时数据）")
        x1,x2,x3 = st.columns(3)
        day_high = x1.number_input("当日最高价", min_value=0.0, value=price, step=0.01)
        day_low = x2.number_input("当日最低价", min_value=0.0, value=price, step=0.01)
        current = x3.number_input("当前价", min_value=0.0, value=price, step=0.01)
        y1,y2,y3 = st.columns(3)
        vwap = y1.number_input("分时均价", min_value=0.0, value=price, step=0.01)
        intraday_amplitude = y2.number_input("当日振幅（%）", min_value=0.0, value=0.0, step=0.1)
        expected_pullback = y3.number_input("预计剩余交易时段回撤（%）", min_value=0.0, value=1.0, step=0.1)
        if day_high > 0 and day_low > 0 and day_high >= day_low and current > 0:
            location = (current-day_low)/(day_high-day_low) if day_high != day_low else 0.5
            vwap_gap = (current/vwap-1)*100 if vwap > 0 else 0
            st.write(f"当前处于日内区间约 **{location*100:.1f}%**；较分时均价 **{vwap_gap:+.2f}%**。")
            flags = []
            if location > 0.85: flags.append("价格靠近日内高位，追入风险偏高")
            if vwap_gap > 2: flags.append("明显高于分时均价，注意回归风险")
            if intraday_amplitude > 5: flags.append("日内振幅较大，波动风险偏高")
            if expected_pullback > 2: flags.append("预计剩余时段回撤超过2%，谨慎入场")
            if flags:
                for f in flags: st.warning(f)
            else:
                st.success("当前手动输入条件未触发上述风险提示；不代表买入信号。")
        else:
            st.info("请填写有效的当日高低价和当前价。")
        st.caption(f"本次使用最近 {len(data)} 条日线数据；指标基于历史数据。最长持仓参数：{max_holding} 个交易日。")
    except Exception as e:
        st.error(f"行情获取或分析失败：{e}")
        st.info("请核对证券代码、网络及 AkShare 数据接口状态。可稍后重试。")
else:
    st.info("输入证券代码后点击“获取行情并分析”。A股代码示例：600519；ETF代码示例：510300。")
    st.markdown("""
    **功能说明**
    - 获取A股/ETF日线行情，计算 MA20、MA60、RSI14、ATR14。
    - 按单笔风险预算估算仓位、止损价和目标价。
    - 提供盘中价格位置、分时均价偏离、振幅及剩余时段回撤的人工过滤。
    - 盘中回撤预估需要自行输入，不是自动预测；本工具不自动下单。
    """)
