# A股智能分析系统

基于 Streamlit 的 A股/ETF 行情分析与风险预算辅助工具。

## 功能
- AkShare 获取 A股与 ETF 日线行情
- MA20、MA60、RSI14、ATR14 指标
- 根据单笔风险预算估算参考止损价、建议股数、投入金额和目标价
- 盘中入场过滤：日内价格位置、较分时均价偏离、日内振幅、预计剩余时段回撤（手动输入）

## 本地运行
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 部署
1. 登录 https://share.streamlit.io/
2. 选择 **Create app**。
3. 选择 GitHub 仓库 `zhang20262829-alt/a-share-trading-system`。
4. Branch 选择 `main`，Main file path 填写 `app.py`。
5. 点击 Deploy，等待构建完成。

## 注意
- 本项目是研究与风险测算辅助工具，不构成投资建议，不提供自动交易或下单。
- 盘中预计剩余时段回撤由使用者手动输入，不是模型自动预测。
- 行情来源为 AkShare 公开数据接口，接口可用性、字段及更新频率可能变化。
- 仓位计算结果仅为数学测算；A股按100股整数倍取整，实际交易还需考虑费用、流动性、涨跌停及交易规则。
