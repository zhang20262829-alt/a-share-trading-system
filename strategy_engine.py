import numpy as np
import pandas as pd

STRATEGIES = {"均线金叉": "golden_cross", "回踩MA20企稳": "pullback", "放量突破20日高点": "breakout"}

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().sort_values("date").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume"]:
        if c not in d: d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["MA20"] = d.close.rolling(20, min_periods=20).mean()
    d["MA60"] = d.close.rolling(60, min_periods=60).mean()
    delta = d.close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI14"] = 100 - 100/(1+rs)
    d.loc[(loss == 0) & (gain > 0), "RSI14"] = 100
    prev = d.close.shift(1)
    tr = pd.concat([(d.high-d.low), (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    d["VOL_MA20"] = d.volume.rolling(20, min_periods=20).mean()
    d["ATR_PCT"] = d.ATR14 / d.close.replace(0, np.nan) * 100
    d["MA60_SLOPE_5"] = d.MA60 / d.MA60.shift(5) - 1
    d["swing_low_10"] = d.low.rolling(10, min_periods=5).min()
    d["trend_up"] = (d.MA20 > d.MA60) & (d.MA60 > d.MA60.shift(5)) & (d.close > d.MA60)
    d["trend_down"] = (d.MA20 < d.MA60) & (d.MA60 < d.MA60.shift(5)) & (d.close < d.MA20)
    d["market_regime"] = np.select([d["ATR_PCT"] >= 4.0, d["trend_up"], d["trend_down"]], ["高波动", "上涨趋势", "下跌趋势"], default="震荡")
    d["golden_cross"] = ((d.MA20 > d.MA60) & (d.MA20.shift(1) <= d.MA60.shift(1)) & (d.close > d.MA20) & d.RSI14.between(50, 72) & d.market_regime.eq("上涨趋势"))
    d["pullback"] = (d.trend_up & d.market_regime.eq("上涨趋势") & (d.low <= d.MA20*1.012) & (d.close > d.MA20) &
                     (d.close > d.open) & d.RSI14.between(45, 68) & (d.volume >= d.VOL_MA20*0.65))
    prior_high = d.high.rolling(20, min_periods=20).max().shift(1)
    d["breakout"] = (d.trend_up & d.market_regime.eq("上涨趋势") & (d.close > prior_high) & (d.close.shift(1) <= prior_high.shift(1)) &
                     (d.volume >= d.VOL_MA20*1.3) & d.RSI14.between(50, 78))
    d["buy_signal"] = d["golden_cross"]
    d["pullback_signal"] = d["pullback"]
    d["breakout_signal"] = d["breakout"]
    d["vol_ma20"] = d["VOL_MA20"]
    d["ma_cross_up"] = (d["MA20"] > d["MA60"]) & (d["MA20"].shift(1) <= d["MA60"].shift(1))
    d["above_ma20"] = d["close"] > d["MA20"]
    d["rsi_in_range"] = d["RSI14"].between(50, 72)
    return d

def fee(notional, commission, min_commission, stamp_tax=0.0):
    return max(notional*commission, min_commission) + notional*stamp_tax

def initial_stop_price(entry, atr, swing_low=None, atr_multiple=2.0):
    """初始止损：ATR止损与近10日结构低点缓冲取较高者，避免止损距离过宽。"""
    if not np.isfinite(entry) or not np.isfinite(atr) or entry <= 0 or atr <= 0:
        return np.nan
    atr_stop = entry - atr_multiple * atr
    structure_stop = swing_low - 0.3 * atr if swing_low is not None and np.isfinite(swing_low) else atr_stop
    return max(0.01, min(entry * 0.995, max(atr_stop, structure_stop)))


def backtest_strategy(data, signal_col, asset_type="A股", initial_cash=5000, risk_budget=100,
                      reward_risk=2.5, max_holding=15, commission=0.0003,
                      stamp_tax=0.0005, min_commission=5.0, lot_size=100,
                      use_market_filter=True, use_dynamic_stop=True):
    """信号日收盘确认、次日开盘买入；动态止损只在当日收盘后更新，次日生效。"""
    d = data.reset_index(drop=True)
    cash, position, trades, curve = float(initial_cash), None, [], []
    tax = stamp_tax if asset_type == "A股" else 0.0
    for i, row in d.iterrows():
        was_flat_at_open = position is None
        if position is not None:
            o, h, l = float(row.open), float(row.high), float(row.low)
            stop, target = position["stop"], position["target"]
            held = i-position["entry_i"]+1
            exit_price, reason = None, None
            if o <= stop: exit_price, reason = o, "跳空止损（按开盘价）"
            elif o >= target: exit_price, reason = o, "跳空止盈（按开盘价）"
            elif l <= stop: exit_price, reason = stop, "动态止损" if stop > position["initial_stop"] else "初始止损"
            elif h >= target: exit_price, reason = target, "止盈"
            elif held >= max_holding: exit_price, reason = float(row.close), "持有期满"
            if exit_price is not None:
                qty, entry = position["qty"], position["entry"]
                sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                net = (exit_price-entry)*qty-position["buy_fee"]-sell_fee
                cash += exit_price*qty-sell_fee
                trades.append({"策略": position["strategy"], "信号日期": position["signal_date"],
                    "买入日期": position["entry_date"], "卖出日期": row.date, "买入价": entry,
                    "卖出价": exit_price, "数量": qty, "初始止损价": position["initial_stop"],
                    "最终止损价": stop, "目标价": target, "净盈亏": net,
                    "收益率(%)": net/(entry*qty)*100, "持有交易日": held, "退出原因": reason})
                position = None
            elif use_dynamic_stop:
                # 收盘后计算新止损，下一交易日才生效；只能抬高止损，不能放宽。
                atr_now = float(row.ATR14) if "ATR14" in row and pd.notna(row.ATR14) else position["entry_atr"]
                position["highest_high"] = max(position["highest_high"], h)
                trail_candidate = position["highest_high"] - 3.0 * atr_now
                breakeven_candidate = position["entry"] if float(row.close) >= position["entry"] + position["initial_risk"] else position["initial_stop"]
                position["stop"] = max(position["stop"], trail_candidate, breakeven_candidate)
        if was_flat_at_open and position is None and i > 0 and bool(d.iloc[i-1][signal_col]):
            sig = d.iloc[i-1]
            if use_market_filter and "market_regime" in sig.index and sig["market_regime"] != "上涨趋势":
                continue
            entry = float(row.open)
            atr = float(sig.ATR14) if pd.notna(sig.ATR14) else np.nan
            swing_low = float(sig.swing_low_10) if "swing_low_10" in sig.index and pd.notna(sig.swing_low_10) else None
            stop = initial_stop_price(entry, atr, swing_low)
            if np.isfinite(entry) and entry > 0 and np.isfinite(stop) and stop < entry:
                per_share_risk = entry-stop
                est_fee_share = max(entry*commission, min_commission/max(1, lot_size))*2 + entry*tax
                qty = int(risk_budget/(per_share_risk+est_fee_share)) if per_share_risk+est_fee_share > 0 else 0
                qty = max(0, qty//lot_size*lot_size)
                qty = min(qty, max(0, int(cash//entry)//lot_size*lot_size))
                buy_fee = fee(entry*qty, commission, min_commission) if qty else 0
                while qty and entry*qty+buy_fee > cash:
                    qty -= lot_size
                    buy_fee = fee(entry*qty, commission, min_commission) if qty else 0
                if qty:
                    cash -= entry*qty+buy_fee
                    initial_risk = entry-stop
                    position = {"strategy": STRATEGIES.get(signal_col, signal_col), "entry": entry,
                        "stop": stop, "initial_stop": stop, "initial_risk": initial_risk,
                        "entry_atr": atr, "highest_high": float(row.high),
                        "target": entry+initial_risk*reward_risk, "qty": qty,
                        "entry_i": i, "entry_date": row.date, "signal_date": sig.date, "buy_fee": buy_fee}
                    # 买入日仍使用入场前确定的初始止损，避免同日数据反向影响止损。
                    if float(row.open) <= stop or float(row.low) <= stop:
                        exit_price = float(row.open) if float(row.open) <= stop else stop
                        sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                        net = (exit_price-entry)*qty-buy_fee-sell_fee
                        cash += exit_price*qty-sell_fee
                        trades.append({"策略": position["strategy"], "信号日期": sig.date, "买入日期": row.date,
                            "卖出日期": row.date, "买入价": entry, "卖出价": exit_price, "数量": qty,
                            "初始止损价": stop, "最终止损价": stop, "目标价": position["target"],
                            "净盈亏": net, "收益率(%)": net/(entry*qty)*100,
                            "持有交易日": 1, "退出原因": "买入当日触发初始止损"})
                        position = None
                    elif float(row.high) >= position["target"]:
                        exit_price = position["target"]
                        sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                        net = (exit_price-entry)*qty-buy_fee-sell_fee
                        cash += exit_price*qty-sell_fee
                        trades.append({"策略": position["strategy"], "信号日期": sig.date, "买入日期": row.date,
                            "卖出日期": row.date, "买入价": entry, "卖出价": exit_price, "数量": qty,
                            "初始止损价": stop, "最终止损价": stop, "目标价": position["target"],
                            "净盈亏": net, "收益率(%)": net/(entry*qty)*100,
                            "持有交易日": 1, "退出原因": "买入当日触发止盈"})
        equity = cash
        if position is not None:
            mark = float(row.close)
            equity += mark*position["qty"]-fee(mark*position["qty"], commission, min_commission, tax)
        curve.append({"date": row.date, "equity": equity})
    return pd.DataFrame(trades), pd.DataFrame(curve)

def summarize_backtest(trades, curve, initial_cash):
    if curve.empty: return {"交易次数":0,"胜率(%)":np.nan,"净盈亏":0.0,"累计收益率(%)":0.0,"最大回撤(%)":0.0,"盈利因子":np.nan}
    eq = curve.equity.astype(float)
    dd = eq/eq.cummax()-1
    wins = trades.loc[trades["净盈亏"]>0,"净盈亏"] if not trades.empty else pd.Series(dtype=float)
    losses = trades.loc[trades["净盈亏"]<0,"净盈亏"] if not trades.empty else pd.Series(dtype=float)
    gp, gl = float(wins.sum()), abs(float(losses.sum()))
    return {"交易次数":len(trades),"胜率(%)":round(len(wins)/len(trades)*100,2) if len(trades) else np.nan,
        "净盈亏":round(float(trades["净盈亏"].sum()),2) if len(trades) else 0.0,
        "累计收益率(%)":round((float(eq.iloc[-1])/initial_cash-1)*100,2),
        "最大回撤(%)":round(float(dd.min())*100,2),
        "盈利因子":round(gp/gl,3) if gl else (float("inf") if gp else np.nan)}
