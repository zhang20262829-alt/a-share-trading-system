import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from strategy_engine import add_indicators as add_strategy_indicators, backtest_strategy, summarize_backtest, initial_stop_price
from leader_radar import build_leader_radar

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
    commission_pct = st.number_input("单边佣金费率（%）", min_value=0.0, value=0.03, step=0.01) / 100
    stock_stamp_pct = st.number_input("A股卖出印花税（%）", min_value=0.0, value=0.05, step=0.01) / 100

asset_type = st.radio("资产类型", ["A股", "ETF"], horizontal=True)
symbol = st.text_input("证券代码", value="600519" if asset_type == "A股" else "510300").strip()
adjust = st.selectbox("复权方式（A股）", ["不复权", "前复权", "后复权"], index=1) if asset_type == "A股" else "不复权"
adjust_map = {"不复权": "", "前复权": "qfq", "后复权": "hfq"}

def normalize_history(df, source_name):
    if df is None or df.empty:
        raise ValueError(f"{source_name}返回空数据")
    # 兼容东方财富中文列名，以及腾讯/新浪英文列名
    df = df.rename(columns={
        "日期":"date", "开盘":"open", "收盘":"close", "最高":"high", "最低":"low",
        "成交量":"volume", "成交额":"amount", "振幅":"amplitude", "换手率":"turnover",
        "成交量(手)":"volume", "日期时间":"date"
    })
    required = ["date", "open", "close", "high", "low"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{source_name}行情字段不完整：{', '.join(missing)}")
    for c in ["open", "close", "high", "low", "volume", "amount", "amplitude", "turnover"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "open", "close", "high", "low"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{source_name}没有可用的有效K线")
    df.attrs["data_source"] = source_name
    return df

@st.cache_data(ttl=900, show_spinner=False)
def load_history(kind: str, code: str, adj: str):
    end_date = pd.Timestamp.today().strftime("%Y%m%d")
    errors = []
    if kind == "A股":
        # 东方财富为主源；被限流/断连时自动切换腾讯历史日线。
        providers = [
            ("东方财富", lambda: ak.stock_zh_a_hist_em(
                symbol=code, period="daily", start_date="20200101",
                end_date=end_date, adjust=adj
            )),
            ("腾讯备用源", lambda: ak.stock_zh_a_hist_tx(
                symbol=code, start_date="20200101", end_date=end_date, adjust=adj
            )),
        ]
    else:
        # ETF 主用东方财富；备用新浪。新浪代码需带 sh/sz 市场前缀。
        market = "sh" if code.startswith(("5", "6", "9")) else "sz"
        providers = [
            ("东方财富", lambda: ak.fund_etf_hist_em(
                symbol=code, period="daily", start_date="20200101",
                end_date=end_date, adjust=""
            )),
            ("新浪备用源", lambda: ak.fund_etf_hist_sina(symbol=market + code)),
        ]
    for source_name, fetcher in providers:
        try:
            df = normalize_history(fetcher(), source_name)
            # 新浪ETF接口可能返回全量历史，统一截取所需区间。
            df = df[df["date"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True)
            if not df.empty:
                return df
            errors.append(f"{source_name}: 查询区间内无数据")
        except Exception as exc:
            errors.append(f"{source_name}: {str(exc)[:220]}")
    raise RuntimeError("所有行情数据源均获取失败。\n" + "\n".join(errors) +
                       "\n建议等待几分钟后再试；若持续失败，请检查 Streamlit Cloud 网络或更新 AkShare。")

def add_indicators(df):
    data = df.copy()
    data["MA20"] = data["close"].rolling(20).mean()
    data["MA60"] = data["close"].rolling(60).mean()
    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI14"] = 100 - (100 / (1 + rs))
    prev_close = data["close"].shift(1)
    tr = pd.concat([(data["high"] - data["low"]),
                    (data["high"] - prev_close).abs(),
                    (data["low"] - prev_close).abs()], axis=1).max(axis=1)
    data["ATR14"] = tr.rolling(14).mean()
    # 收盘后确认的趋势信号：MA20当日上穿MA60，收盘价在MA20上方且RSI处于50至70。
    data["ma_cross_up"] = (data["MA20"] > data["MA60"]) & (data["MA20"].shift(1) <= data["MA60"].shift(1))
    data["above_ma20"] = data["close"] > data["MA20"]
    data["rsi_in_range"] = data["RSI14"].between(50, 70, inclusive="both")
    data["buy_signal"] = data["ma_cross_up"] & data["above_ma20"] & data["rsi_in_range"]

    # 增加两类更贴近趋势波段的候选策略，所有信号均在当日收盘后确认。
    data["vol_ma20"] = data["volume"].rolling(20).mean() if "volume" in data.columns else np.nan
    trend_up = (data["MA20"] > data["MA60"]) & (data["MA60"] > data["MA60"].shift(5)) & (data["close"] > data["MA60"])
    vol_ok_pullback = (data["volume"] >= data["vol_ma20"] * 0.7) if "volume" in data.columns else pd.Series(True, index=data.index)
    data["pullback_signal"] = (
        trend_up & (data["low"] <= data["MA20"] * 1.015) &
        (data["close"] >= data["MA20"]) & (data["close"].shift(1) < data["MA20"].shift(1)) &
        (data["close"] > data["open"]) &
        data["RSI14"].between(45, 68) & vol_ok_pullback
    )
    prior_high20 = data["high"].rolling(20).max().shift(1)
    vol_ok_breakout = (data["volume"] >= data["vol_ma20"] * 1.2) if "volume" in data.columns else pd.Series(False, index=data.index)
    data["breakout_signal"] = (
        trend_up & (data["close"] > prior_high20) &
        (data["close"].shift(1) <= prior_high20.shift(1)) & vol_ok_breakout &
        data["RSI14"].between(50, 75)
    )
    return data


def evaluate_signal_history(data, signal_col, kind, rr, hold_limit, commission, stamp_tax, capital=5000, risk_budget=100):
    """按真实持仓顺序验证单一策略；持仓期间出现的后续信号不重复开仓。"""
    trades, _ = backtest_strategy(
        data, signal_col, asset_type=kind, initial_cash=capital, risk_budget=risk_budget,
        reward_risk=rr, max_holding=hold_limit, commission=commission,
        stamp_tax=stamp_tax, min_commission=5.0, lot_size=100
    )
    completed = {}
    if not trades.empty:
        for _, trade in trades.iterrows():
            completed[pd.Timestamp(trade["信号日期"])] = trade
    records = []
    for idx in data.index[data[signal_col].fillna(False)]:
        signal_row = data.iloc[idx]
        signal_date = pd.Timestamp(signal_row["date"])
        trade = completed.get(signal_date)
        if trade is not None:
            net = float(trade["净盈亏"])
            result = "成功（净盈利）" if net > 0 else "失败（净亏损/持平）"
            records.append({"信号日期": signal_date, "策略": signal_col,
                "次日买入日期": trade["买入日期"], "模拟买入价": trade["买入价"],
                "止损价": trade.get("最终止损价", trade.get("初始止损价", trade.get("止损价", np.nan))), "目标价": trade["目标价"],
                "验证结果": result, "退出日期": trade["卖出日期"], "净收益率(%)": trade["收益率(%)"]})
        elif idx == len(data)-1:
            records.append({"信号日期": signal_date, "策略": signal_col, "次日买入日期": pd.NaT,
                "模拟买入价": np.nan, "止损价": np.nan, "目标价": np.nan,
                "验证结果": "等待下一交易日", "退出日期": pd.NaT, "净收益率(%)": np.nan})
        else:
            records.append({"信号日期": signal_date, "策略": signal_col, "次日买入日期": pd.NaT,
                "模拟买入价": np.nan, "止损价": np.nan, "目标价": np.nan,
                "验证结果": "未完成（持仓中或信号未执行）", "退出日期": pd.NaT, "净收益率(%)": np.nan})
    return pd.DataFrame(records)


def run_backtest(data, kind, cash, risk_budget, rr, hold_limit, commission, stamp_tax):
    """信号日收盘确认，下一交易日开盘成交；止损/止盈同日触及时按止损优先的保守假设。"""
    trades = []
    position = None
    equity = float(cash)
    equity_curve = []
    for i in range(len(data)):
        row = data.iloc[i]
        if position is not None:
            entry = position["entry"]
            stop = position["stop"]
            target = position["target"]
            held = i - position["entry_i"] + 1
            exit_price = None
            reason = None
            if row["low"] <= stop:
                exit_price, reason = stop, "止损"
            elif row["high"] >= target:
                exit_price, reason = target, "止盈"
            elif held >= hold_limit:
                exit_price, reason = float(row["close"]), "到期退出"
            if exit_price is not None:
                qty = position["qty"]
                gross = (exit_price - entry) * qty
                fees = (entry * qty + exit_price * qty) * commission
                if kind == "A股":
                    fees += exit_price * qty * stamp_tax
                net = gross - fees
                equity += net
                trades.append({"信号日期": position["signal_date"], "买入日期": position["entry_date"], "卖出日期": row["date"],
                               "买入价": entry, "卖出价": exit_price, "数量": qty,
                               "净盈亏": net, "收益率(%)": net / (entry * qty) * 100 if entry * qty else 0,
                               "持有交易日": held, "退出原因": reason})
                position = None
        # 仅在空仓时读取前一交易日收盘后形成的信号，避免同日收盘价成交的前视偏差。
        if position is None and i > 0 and bool(data.iloc[i - 1]["buy_signal"]):
            entry = float(row["open"])
            atr = float(data.iloc[i - 1]["ATR14"]) if pd.notna(data.iloc[i - 1]["ATR14"]) else entry * 0.03
            stop = max(0.01, entry - 2 * atr)
            per_share_risk = entry - stop
            if per_share_risk > 0:
                qty = int(risk_budget / per_share_risk)
                if kind == "A股":
                    qty = (qty // 100) * 100
                qty = min(qty, int(cash / entry))
                if kind == "A股":
                    qty = (qty // 100) * 100
                if qty > 0:
                    position = {"entry": entry, "stop": stop,
                                "target": entry + per_share_risk * rr,
                                "qty": qty, "entry_i": i, "entry_date": row["date"],
                                "signal_date": data.iloc[i - 1]["date"]}
        marked_equity = equity
        if position is not None:
            unrealized = (float(row["close"]) - position["entry"]) * position["qty"]
            estimated_fees = (position["entry"] * position["qty"] + float(row["close"]) * position["qty"]) * commission
            if kind == "A股":
                estimated_fees += float(row["close"]) * position["qty"] * stamp_tax
            marked_equity += unrealized - estimated_fees
        equity_curve.append({"date": row["date"], "equity": marked_equity})
    # 回测结束仍持仓的交易按最后收盘价平仓，计入结果。
    if position is not None:
        row = data.iloc[-1]
        qty = position["qty"]
        exit_price = float(row["close"])
        gross = (exit_price - position["entry"]) * qty
        fees = (position["entry"] * qty + exit_price * qty) * commission
        if kind == "A股":
            fees += exit_price * qty * stamp_tax
        net = gross - fees
        equity += net
        trades.append({"信号日期": position["signal_date"], "买入日期": position["entry_date"], "卖出日期": row["date"],
                       "买入价": position["entry"], "卖出价": exit_price, "数量": qty,
                       "净盈亏": net, "收益率(%)": net / (position["entry"] * qty) * 100,
                       "持有交易日": len(data) - position["entry_i"], "退出原因": "回测结束平仓"})
        if equity_curve:
            equity_curve[-1]["equity"] = equity
    return pd.DataFrame(trades), pd.DataFrame(equity_curve)

st.divider()
st.header("🚀 A股龙头雷达 V1.0")
st.caption("全市场板块扫描 · 板块相对强度 · 龙头候选排序。评分用于研究筛选，不代表上涨概率或买入建议。")

@st.cache_data(ttl=300, show_spinner=False)
def load_leader_radar_cached():
    return build_leader_radar(ak)

if st.button("扫描全市场龙头候选", type="primary", key="run_leader_radar"):
    try:
        with st.spinner("正在扫描行业、概念板块及其成分股，请稍候…"):
            sector_rank, leader_candidates, radar_notes = load_leader_radar_cached()
        st.subheader("最强板块排名")
        st.dataframe(sector_rank.head(12), use_container_width=True, hide_index=True)
        st.subheader("龙头候选排名")
        display_cols = ["代码", "名称", "所属板块", "板块类型", "涨跌幅", "板块涨幅",
                        "LRI", "成交额", "换手率", "龙头评分", "候选阶段", "筛选提示"]
        display_cols = [c for c in display_cols if c in leader_candidates.columns]
        st.dataframe(leader_candidates[display_cols].head(30), use_container_width=True, hide_index=True)
        if not leader_candidates.empty:
            top = leader_candidates.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("当前领先候选", f"{top['名称']}（{top['代码']}）")
            m2.metric("龙头评分", f"{top['龙头评分']:.1f}/100")
            m3.metric("个股涨幅", f"{top['涨跌幅']:+.2f}%")
            m4.metric("相对板块强度 LRI", f"{top['LRI']:+.2f}%")
        st.download_button(
            "下载龙头候选 CSV",
            leader_candidates.to_csv(index=False).encode("utf-8-sig"),
            file_name="a_share_leader_candidates.csv",
            mime="text/csv",
        )
        with st.expander("数据口径与限制", expanded=True):
            for note in radar_notes:
                st.write("- " + note)
    except Exception as exc:
        st.error(f"龙头雷达扫描失败：{exc}")
        st.info("可能是 AkShare 接口暂时不可用、数据字段更新或访问受限。请稍后重试。")

if st.button("获取行情并分析", type="primary"):
    try:
        with st.spinner("正在获取公开行情并计算指标…"):
            data = add_strategy_indicators(load_history(asset_type, symbol, adjust_map.get(adjust, "")))
        if len(data) < 60:
            st.warning("历史数据不足60个交易日，MA60和买入信号的参考价值有限。")
        last = data.iloc[-1]
        price = float(last["close"])
        atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else price * 0.03
        swing_low = float(last["swing_low_10"]) if "swing_low_10" in last.index and pd.notna(last["swing_low_10"]) else None
        stop_price = initial_stop_price(price, atr, swing_low)
        risk_per_share = max(0.01, price - stop_price)
        estimated_fee_per_share = max(price * commission_pct, 5.0 / 100) * 2
        if asset_type == "A股":
            estimated_fee_per_share += price * stock_stamp_pct
        shares = int(risk_per_trade / (risk_per_share + estimated_fee_per_share))
        if asset_type in ["A股", "ETF"]:
            shares = (shares // 100) * 100
        shares = min(max(0, shares), int(capital / price))
        if asset_type == "A股":
            shares = (shares // 100) * 100
        invest = shares * price
        stop_loss = shares * (risk_per_share + estimated_fee_per_share)
        target_price = price + risk_per_share * reward_risk

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最新收盘价", f"{price:.3f}")
        c2.metric("MA20", f"{last['MA20']:.3f}" if pd.notna(last["MA20"]) else "数据不足")
        c3.metric("MA60", f"{last['MA60']:.3f}" if pd.notna(last["MA60"]) else "数据不足")
        c4.metric("RSI(14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "数据不足")

        regime = str(last.get("market_regime", "数据不足"))
        regime_text = {
            "上涨趋势": "允许寻找趋势买点；仍需满足策略信号、风险预算和入场过滤。",
            "震荡": "趋势优势不足；暂停主动追买，等待方向确认。",
            "下跌趋势": "趋势跟随策略暂停新买入，优先观望。",
            "高波动": "波动过高，暂停新买入或等待ATR回落。"
        }.get(regime, "历史数据不足，暂不判断市场环境。")
        st.subheader("市场环境识别")
        rg1, rg2, rg3 = st.columns(3)
        rg1.metric("当前环境", regime)
        rg2.metric("ATR/收盘价", f"{last['ATR_PCT']:.2f}%" if pd.notna(last.get("ATR_PCT", np.nan)) else "数据不足")
        rg3.metric("MA60近5日斜率", f"{last['MA60_SLOPE_5']*100:+.2f}%" if pd.notna(last.get("MA60_SLOPE_5", np.nan)) else "数据不足")
        if regime == "上涨趋势":
            st.success(regime_text)
        elif regime == "高波动":
            st.warning(regime_text)
        else:
            st.info(regime_text)
        st.caption("判定规则：ATR14/收盘价≥4%优先判为高波动；否则结合MA20与MA60相对位置、MA60近5日斜率和收盘价位置区分上涨、下跌与震荡。4%为待样本外验证的初始阈值。")

        st.subheader("K线图与买入信号")
        plot_data = data.tail(180).copy()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[0.75, 0.25], subplot_titles=("日K线 / 均线 / 买入信号", "成交量"))
        fig.add_trace(go.Candlestick(x=plot_data["date"], open=plot_data["open"], high=plot_data["high"],
                                     low=plot_data["low"], close=plot_data["close"], name="日K线"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_data["date"], y=plot_data["MA20"], name="MA20", line=dict(width=1.4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_data["date"], y=plot_data["MA60"], name="MA60", line=dict(width=1.4)), row=1, col=1)
        marker_specs = [
            ("buy_signal", "均线金叉", "triangle-up", 11),
            ("pullback_signal", "回踩MA20企稳", "circle", 9),
            ("breakout_signal", "放量突破20日高点", "diamond", 10),
        ]
        for signal_col, signal_name, marker_symbol, marker_size in marker_specs:
            marked = plot_data[plot_data[signal_col].fillna(False)]
            if not marked.empty:
                fig.add_trace(go.Scatter(x=marked["date"], y=marked["low"] * 0.985,
                                         mode="markers", marker=dict(symbol=marker_symbol, size=marker_size),
                                         name=signal_name), row=1, col=1)
        if "volume" in plot_data.columns:
            fig.add_trace(go.Bar(x=plot_data["date"], y=plot_data["volume"], name="成交量"), row=2, col=1)
        fig.update_layout(height=680, xaxis_rangeslider_visible=False, legend_orientation="h",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        latest_signal = bool(last["buy_signal"])
        if latest_signal:
            st.success("最新交易日触发趋势型买入观察信号。信号在收盘后确认，策略回测按下一交易日开盘价模拟买入；不等于保证上涨。")
        else:
            # 分别说明最新交易日未满足的条件，避免将历史信号误认为当前信号。
            failed = []
            if not bool(last["ma_cross_up"]):
                failed.append("最新交易日没有出现MA20上穿MA60（这是当前策略的触发条件）")
            if not bool(last["above_ma20"]):
                failed.append("收盘价未站上MA20")
            if not bool(last["rsi_in_range"]):
                rsi_now = float(last["RSI14"]) if pd.notna(last["RSI14"]) else float("nan")
                failed.append(f"RSI不在50—70区间（当前{rsi_now:.1f}）" if np.isfinite(rsi_now) else "RSI数据不足")
            st.warning("最新交易日没有触发买入信号。未满足条件：" + "；".join(failed) + "。")
            visible_signals = plot_data.loc[plot_data["buy_signal"], "date"]
            all_signals = data.loc[data["buy_signal"], "date"]
            if len(visible_signals):
                st.caption(f"最近180个交易日内最近一次信号日：{visible_signals.iloc[-1].date()}。")
            elif len(all_signals):
                st.caption(f"最近180个交易日内没有信号；全历史最近信号日：{all_signals.iloc[-1].date()}（早于当前K线图范围）。")
            else:
                st.caption("当前全部历史数据中尚未出现符合条件的信号。")

        st.subheader("最近10个交易日买点与信号正确率验证")
        strategy_map = {
            "均线金叉": "buy_signal",
            "回踩MA20企稳": "pullback_signal",
            "放量突破20日高点": "breakout_signal",
        }
        accuracy_frames = []
        recent_frames = []
        recent_start = max(0, len(data) - 10)
        for strategy_name, signal_col in strategy_map.items():
            checked = evaluate_signal_history(data, signal_col, asset_type, reward_risk,
                                              int(max_holding), commission_pct, stock_stamp_pct, capital, risk_per_trade)
            if not checked.empty:
                checked["策略名称"] = strategy_name
                accuracy_frames.append(checked)
                checked["信号索引"] = checked["信号日期"].map(
                    {d: i for i, d in enumerate(data["date"])}
                )
                recent_frames.append(checked[checked["信号索引"] >= recent_start].copy())

        if recent_frames and any(not frame.empty for frame in recent_frames):
            recent_table = pd.concat(recent_frames, ignore_index=True)
            recent_table = recent_table[["信号日期", "策略名称", "次日买入日期", "模拟买入价",
                                         "止损价", "目标价", "验证结果", "退出日期", "净收益率(%)"]]
            st.caption("只展示最近10个交易日内实际出现的信号，不再回溯展示几年前的最近10次信号。信号日收盘后确认，次日开盘模拟买入。")
            st.dataframe(recent_table.sort_values(["信号日期", "策略名称"], ascending=[False, True]),
                         use_container_width=True, hide_index=True)
        else:
            st.info("最近10个交易日内没有触发这三类买入策略。")

        if accuracy_frames:
            all_checks = pd.concat(accuracy_frames, ignore_index=True)
            all_checks = all_checks[all_checks["验证结果"].isin(
                ["成功（净盈利）", "失败（净亏损/持平）", "成功（达到止盈）", "成功（到期仍盈利）", "失败（触发止损）", "失败（到期亏损/持平）"]
            )]
            summary_rows = []
            for strategy_name in strategy_map:
                subset = all_checks[all_checks["策略名称"] == strategy_name]
                total = len(subset)
                wins_count = subset["验证结果"].str.startswith("成功").sum()
                summary_rows.append({"买入策略": strategy_name, "已验证信号数": total,
                                     "盈利次数": int(wins_count), "亏损次数": int(total - wins_count),
                                     "正确率/盈利率(%)": round(wins_count / total * 100, 1) if total else np.nan})
            st.markdown("**历史信号正确率对比**")
            st.caption(f"统计口径：仅在上涨趋势环境中执行；次日开盘买入；初始止损结合ATR×2与近10日结构低点；盈利达到1R后止损至少抬至成本价，并按最高价-3×ATR动态追踪（收盘更新、次日生效）；目标盈亏比1:{reward_risk:g}；最长持有{int(max_holding)}个交易日；未走完验证周期的信号不计入正确率。")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
            st.caption("正确率按已完成验证的模拟交易中净收益为正的比例计算；它是历史样本统计，不代表未来成功概率。三种策略信号分别独立验证，可能出现日期重叠。")
            st.markdown("**三种策略独立组合回测对比**")
            comparison_rows = []
            split_idx = max(61, int(len(data) * 0.7))
            has_oos = split_idx < len(data) - 5
            for strategy_name, signal_col in strategy_map.items():
                strategy_trades, strategy_curve = backtest_strategy(
                    data, signal_col, asset_type, capital, risk_per_trade, reward_risk,
                    int(max_holding), commission_pct, stock_stamp_pct, min_commission=5.0, lot_size=100
                )
                full_summary = summarize_backtest(strategy_trades, strategy_curve, capital)
                row_result = {"策略": strategy_name, **full_summary}
                if has_oos:
                    # 指标在全量历史上先计算，测试区间只截取时间尾段；首个测试日不继承训练期持仓。
                    test_data = data.iloc[split_idx-1:].reset_index(drop=True)
                    test_trades, test_curve = backtest_strategy(
                        test_data, signal_col, asset_type, capital, risk_per_trade, reward_risk,
                        int(max_holding), commission_pct, stock_stamp_pct, min_commission=5.0, lot_size=100
                    )
                    oos = summarize_backtest(test_trades, test_curve, capital)
                    row_result.update({
                        "样本外交易次数": oos["交易次数"],
                        "样本外胜率(%)": oos["胜率(%)"],
                        "样本外收益率(%)": oos["累计收益率(%)"],
                        "样本外最大回撤(%)": oos["最大回撤(%)"],
                        "样本外盈利因子": oos["盈利因子"]
                    })
                comparison_rows.append(row_result)
            st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)
            if has_oos:
                st.caption(f"样本外区间为历史数据最后约30%（从{data.iloc[split_idx]['date'].date()}开始），没有用该区间调参。各策略独立回测，测试期不继承训练期持仓。样本外交易次数过少时，统计结论不可靠。")
            st.caption("对比表为每种策略各自独立运行的单策略组合回测，持仓期间不叠加新仓；不能把三条策略的收益简单相加。")

        st.subheader("风险预算测算（按最新收盘价示例）")
        st.caption("初始止损参考：ATR×2与近10日结构低点下方0.3×ATR，取更靠近买入价的一侧；动态止损：盈利达到1R后至少抬至成本价，并结合持仓最高价-3×ATR追踪。当前展示为参考测算，不代表已持仓。")
        a, b, c, d = st.columns(4)
        a.metric("参考止损价", f"{stop_price:.3f}")
        b.metric("建议股数", f"{shares:,}")
        c.metric("预计投入", f"¥{invest:,.2f}")
        d.metric("计划止损金额", f"¥{stop_loss:,.2f}")
        st.metric(f"目标价（盈亏比 1:{reward_risk:g}）", f"{target_price:.3f}")
        if shares == 0:
            st.warning("按当前风险预算、止损距离和本金，无法买入一个最小交易单位。不要为凑整而突破风险上限。")
        if stop_loss > risk_per_trade + 0.01:
            st.warning("含估算交易费用后的测算风险超过单笔预算，请减少仓位或重新评估止损。")
        if max_account_loss < risk_per_trade:
            st.warning("单笔风险预算已高于账户最大可接受亏损，请先调整风险参数。")


        st.subheader("固定止损 vs 动态止损：历史效果对比")
        st.caption("采用同一历史行情、同一买入信号、同一次日开盘入场、同一初始止损、同一仓位算法、同一止盈目标和持有期限；唯一差异是动态组在收盘后上移止损、下一交易日生效，固定组始终保持初始止损。这样比较的是止损管理方式本身，而不是不同买点。")
        stop_compare_rows = []
        stop_compare_details = []
        for strategy_name, signal_col in strategy_map.items():
            for stop_mode, dynamic_flag in [("固定止损", False), ("动态止损", True)]:
                cmp_trades, cmp_curve = backtest_strategy(
                    data, signal_col, asset_type, capital, risk_per_trade, reward_risk,
                    int(max_holding), commission_pct, stock_stamp_pct,
                    min_commission=5.0, lot_size=100, use_market_filter=True,
                    use_dynamic_stop=dynamic_flag
                )
                cmp_stats = summarize_backtest(cmp_trades, cmp_curve, capital)
                avg_hold = round(float(cmp_trades["持有交易日"].mean()), 2) if not cmp_trades.empty else np.nan
                stop_count = int(cmp_trades["退出原因"].astype(str).str.contains("止损").sum()) if not cmp_trades.empty else 0
                stop_compare_rows.append({
                    "买入策略": strategy_name, "止损方式": stop_mode,
                    "交易次数": cmp_stats["交易次数"], "胜率(%)": cmp_stats["胜率(%)"],
                    "累计收益率(%)": cmp_stats["累计收益率(%)"], "净盈亏(元)": cmp_stats["净盈亏"],
                    "最大回撤(%)": cmp_stats["最大回撤(%)"], "盈利因子": cmp_stats["盈利因子"],
                    "止损退出次数": stop_count, "平均持有日": avg_hold
                })
                if not cmp_trades.empty:
                    detail = cmp_trades.copy()
                    detail.insert(0, "止损方式", stop_mode)
                    detail.insert(0, "买入策略", strategy_name)
                    stop_compare_details.append(detail)
        stop_compare_df = pd.DataFrame(stop_compare_rows)
        st.dataframe(stop_compare_df, use_container_width=True, hide_index=True)
        if stop_compare_details:
            with st.expander("查看固定/动态止损逐笔交易明细"):
                st.dataframe(pd.concat(stop_compare_details, ignore_index=True),
                             use_container_width=True, hide_index=True)
        st.caption("解读重点：不能只看胜率。应同时比较净盈亏、最大回撤、盈利因子、平均持有日和交易次数。若样本数量少或交易集中于单一行情阶段，结果不稳定；该对比是历史模拟，不代表未来效果。日线数据无法还原盘中先后顺序，若同日触及止损与止盈，回测采用止损优先的保守处理。")

        st.subheader("历史回测")
        st.caption(f"规则：市场环境必须为上涨趋势；信号日收盘确认、下一交易日开盘买入；初始止损结合ATR×2与近10日结构低点；持仓期间按最高价-3×ATR追踪止损，收盘后更新、下一交易日生效；设定盈亏比止盈、最长持仓到期退出。回测使用全部历史数据（{data['date'].iloc[0].date()}至{data['date'].iloc[-1].date()}），K线图仅展示最近180个交易日。A股按100股整数手；手续费按侧边栏参数估算。")
        trades, curve = backtest_strategy(data, "buy_signal", asset_type, capital, risk_per_trade, reward_risk,
                                     int(max_holding), commission_pct, stock_stamp_pct, min_commission=5.0, lot_size=100)
        if not curve.empty:
            curve["peak"] = curve["equity"].cummax()
            curve["drawdown"] = curve["equity"] / curve["peak"] - 1
            total_return = (curve["equity"].iloc[-1] / capital - 1) * 100
            max_dd = curve["drawdown"].min() * 100
            wins = int((trades["净盈亏"] > 0).sum()) if not trades.empty else 0
            win_rate = wins / len(trades) * 100 if not trades.empty else 0
            net_profit = float(trades["净盈亏"].sum()) if not trades.empty else 0.0
            gross_profit = float(trades.loc[trades["净盈亏"] > 0, "净盈亏"].sum()) if not trades.empty else 0.0
            gross_loss = abs(float(trades.loc[trades["净盈亏"] < 0, "净盈亏"].sum())) if not trades.empty else 0.0
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0)
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("累计收益率", f"{total_return:.2f}%")
            m2.metric("最大回撤", f"{max_dd:.2f}%")
            m3.metric("交易次数", f"{len(trades)}")
            m4.metric("胜率", f"{win_rate:.1f}%")
            m5.metric("净盈亏", f"¥{net_profit:,.2f}")
            st.line_chart(curve.set_index("date")[["equity"]], height=240)
            st.write(f"盈利因子：**{profit_factor:.2f}**" if np.isfinite(profit_factor) else "盈利因子：**无亏损交易**")
            st.caption("新版回测计入最低佣金、A股卖出印花税、次日开盘跳空止损/止盈；初始止损参考近10日结构低点与ATR，动态止损只上移不下移，按收盘价更新并于下一交易日生效；回测末端未平仓仓位按市值估值。")
            if not trades.empty:
                st.dataframe(trades, use_container_width=True, hide_index=True)
                st.download_button("下载回测交易明细 CSV", trades.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{symbol}_backtest_trades.csv", mime="text/csv")
            else:
                st.info("该历史区间内没有完成的交易。可尝试更长历史区间或其他标的；不要为增加交易次数而随意放宽规则。")

        st.subheader("盘中入场过滤（需手动填写实时数据）")
        x1, x2, x3 = st.columns(3)
        day_high = x1.number_input("当日最高价", min_value=0.0, value=price, step=0.01)
        day_low = x2.number_input("当日最低价", min_value=0.0, value=price, step=0.01)
        current = x3.number_input("当前价", min_value=0.0, value=price, step=0.01)
        y1, y2, y3 = st.columns(3)
        vwap = y1.number_input("分时均价", min_value=0.0, value=price, step=0.01)
        intraday_amplitude = y2.number_input("当日振幅（%）", min_value=0.0, value=0.0, step=0.1)
        expected_pullback = y3.number_input("预计剩余交易时段回撤（%）", min_value=0.0, value=1.0, step=0.1)
        if day_high > 0 and day_low > 0 and day_high >= day_low and current > 0:
            location = (current - day_low) / (day_high - day_low) if day_high != day_low else 0.5
            vwap_gap = (current / vwap - 1) * 100 if vwap > 0 else 0
            st.write(f"当前处于日内区间约 **{location*100:.1f}%**；较分时均价 **{vwap_gap:+.2f}%**。")
            flags = []
            if location > 0.85: flags.append("价格靠近日内高位，追入风险偏高")
            if vwap_gap > 2: flags.append("明显高于分时均价，注意回归风险")
            if intraday_amplitude > 5: flags.append("日内振幅较大，波动风险偏高")
            if expected_pullback > 2: flags.append("预计剩余时段回撤超过2%，谨慎入场")
            if flags:
                for flag in flags: st.warning(flag)
            else:
                st.success("当前手动输入条件未触发上述风险提示；不代表买入信号。")
        else:
            st.info("请填写有效的当日高低价和当前价。")
        st.caption(f"本次使用最近 {len(data)} 条日线数据；最长持仓参数：{max_holding} 个交易日。")
    except Exception as e:
        st.error(f"行情获取或分析失败：{e}")
        st.info("请核对证券代码、网络及 AkShare 数据接口状态。可稍后重试。")
else:
    st.info("输入证券代码后点击“获取行情并分析”。A股代码示例：600519；ETF代码示例：510300。")
    st.markdown("""
    **本次新增功能**
    - 交互式日K蜡烛图，叠加MA20、MA60、成交量和买入信号标记。
    - 趋势型买入观察信号：MA20上穿MA60、收盘价在MA20上方、RSI为50–70。
    - 历史回测：下一交易日开盘成交，ATR止损、目标盈亏比止盈、最长持仓退出。
    - 回测统计累计收益率、最大回撤、交易次数、胜率、净盈亏，并支持下载交易明细。
    **注意：** 回测是基于日线数据的规则模拟，不代表未来收益；未模拟涨跌停无法成交、滑点、停牌等全部市场微观因素。
    """)
