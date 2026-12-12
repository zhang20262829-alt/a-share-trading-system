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
    d["trend_up"] = (d.MA20 > d.MA60) & (d.MA60 > d.MA60.shift(5)) & (d.close > d.MA60)
    d["golden_cross"] = (d.MA20 > d.MA60) & (d.MA20.shift(1) <= d.MA60.shift(1)) & (d.close > d.MA20) & d.RSI14.between(50, 72)
    d["pullback"] = (d.trend_up & (d.low <= d.MA20*1.012) & (d.close > d.MA20) &
                     (d.close > d.open) & d.RSI14.between(45, 68) & (d.volume >= d.VOL_MA20*0.65))
    prior_high = d.high.rolling(20, min_periods=20).max().shift(1)
    d["breakout"] = (d.trend_up & (d.close > prior_high) & (d.close.shift(1) <= prior_high.shift(1)) &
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

def backtest_strategy(data, signal_col, asset_type="A股", initial_cash=5000, risk_budget=100,
                      reward_risk=2.5, max_holding=15, commission=0.0003,
                      stamp_tax=0.0005, min_commission=5.0, lot_size=100):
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
            elif l <= stop: exit_price, reason = stop, "止损"
            elif h >= target: exit_price, reason = target, "止盈"
            elif held >= max_holding: exit_price, reason = float(row.close), "持有期满"
            if exit_price is not None:
                qty, entry = position["qty"], position["entry"]
                sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                net = (exit_price-entry)*qty-position["buy_fee"]-sell_fee
                cash += exit_price*qty-sell_fee
                trades.append({"策略": position["strategy"], "信号日期": position["signal_date"],
                    "买入日期": position["entry_date"], "卖出日期": row.date, "买入价": entry,
                    "卖出价": exit_price, "数量": qty, "止损价": stop, "目标价": target,
                    "净盈亏": net, "收益率(%)": net/(entry*qty)*100, "持有交易日": held, "退出原因": reason})
                position = None
        if was_flat_at_open and position is None and i > 0 and bool(d.iloc[i-1][signal_col]):
            sig = d.iloc[i-1]
            entry = float(row.open)
            atr = float(sig.ATR14) if pd.notna(sig.ATR14) else np.nan
            if np.isfinite(entry) and entry > 0 and np.isfinite(atr) and atr > 0:
                stop = max(0.01, entry-2*atr)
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
                    position = {"strategy": STRATEGIES.get(signal_col, signal_col), "entry": entry,
                        "stop": stop, "target": entry+per_share_risk*reward_risk, "qty": qty,
                        "entry_i": i, "entry_date": row.date, "signal_date": sig.date, "buy_fee": buy_fee}
                    # 入场当日即检查止损；日K无法确定先后时采用止损优先。
                    if float(row.low) <= stop:
                        exit_price = float(row.open) if float(row.open) <= stop else stop
                        sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                        net = (exit_price-entry)*qty-buy_fee-sell_fee
                        cash += exit_price*qty-sell_fee
                        trades.append({"策略": position["strategy"], "信号日期": sig.date, "买入日期": row.date,
                            "卖出日期": row.date, "买入价": entry, "卖出价": exit_price, "数量": qty,
                            "止损价": stop, "目标价": position["target"], "净盈亏": net,
                            "收益率(%)": net/(entry*qty)*100, "持有交易日": 1, "退出原因": "买入当日触发止损"})
                        position = None
                    elif float(row.high) >= position["target"]:
                        exit_price = position["target"]
                        sell_fee = fee(exit_price*qty, commission, min_commission, tax)
                        net = (exit_price-entry)*qty-buy_fee-sell_fee
                        cash += exit_price*qty-sell_fee
                        trades.append({"策略": position["strategy"], "信号日期": sig.date, "买入日期": row.date,
                            "卖出日期": row.date, "买入价": entry, "卖出价": exit_price, "数量": qty,
                            "止损价": stop, "目标价": position["target"], "净盈亏": net,
                            "收益率(%)": net/(entry*qty)*100, "持有交易日": 1, "退出原因": "买入当日触发止盈"})
                        position = None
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
