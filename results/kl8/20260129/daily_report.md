# KL8 今日完整报告（AutoGluon TimeSeries 优先）
*生成日期: 2026-01-29*

## 1. 数据更新
- 数据源: https://data.17500.cn/kl8_asc.txt
- 记录数: 1849
- 最新期号/日期: 2026028 / 2026-01-28
- 数据文件: `data/kl8/kl8_data.csv`, `data/kl8/kl8_2026-01-28.csv`

## 2. AutoGluon TimeSeries 全流程（深度模式）
- 入口: `strategies/advanced_autogluon_predictor.py::run_full_advanced_experiment`
- time_limit_multiplier: 2.0（深度）
- 预设: fast_training / medium_quality / high_quality / best_quality
- HPO: 10 trials（autogluon.core.space 缺失 → 默认HPO）
- 输出:
  - `results/kl8/20260129/advanced_report.txt`
  - `results/kl8/20260129/advanced_predictions.json`
  - `results/kl8/20260129/model_analysis.json`

### 2.1 AutoGluon 推荐号码
- **autogluon_10**: [14, 17, 28, 37, 51, 52, 58, 62, 71, 73]
- **zhihu_10**: [2, 4, 17, 28, 40, 44, 51, 58, 62, 77]
- **jackpot_10**: [17, 18, 28, 32, 33, 51, 71, 73, 75, 76]
- **fusion_10**: [17, 28, 37, 51, 52, 58, 62, 71, 73, 75]
- **conservative_10**: [14, 17, 28, 37, 51, 52, 58, 62, 71, 73]
- **aggressive_10**: [14, 17, 28, 37, 51, 52, 58, 62, 71, 73]
- **core_5**: [28, 51, 58, 62, 73]
- **fusion_9**: [17, 28, 37, 51, 58, 62, 71, 73, 75]
- **fusion_8**: [17, 28, 51, 58, 62, 71, 73, 75]
- **fusion_7**: [17, 28, 51, 58, 62, 71, 73]
- **fusion_6**: [17, 28, 51, 58, 62, 73]
- **fusion_5**: [17, 28, 51, 62, 73]

## 3. 分级优化报告（综合策略）
- 报告路径: `results/kl8/20260129/tiered_jackpot_optimization_report.md`
- 十中十: [5, 12, 15, 36, 38, 56, 58, 63, 64, 73]
- 九中九:  [15, 17, 21, 53, 58, 63, 71, 73, 78]
- 八中八:  [5, 15, 17, 21, 23, 41, 48, 51]
- 七中七:  [5, 15, 17, 21, 23, 41, 51]
- 六中六:  [24, 28, 45, 53, 62, 63]
- 五中五:  [15, 41, 53, 63, 78]

## 4. 发现的问题（AutoGluon 训练日志）
- 时间频率被推断为 `ns`（非日频），可能影响季节性/趋势建模。
- Chronos-Bolt 量化范围与当前 quantiles 不一致，预测被截断。
- AutoETS 对全部 80 条序列失败 → 回退 SeasonalNaive。
- PerQuantileTabular / LinearStacker 训练异常（shape mismatch）。

## 5. 下一步优化建议
- 显式使用 `Date` 字段构造日频时间索引，避免 `ns` 频率推断。
- 若继续使用 Chronos-Bolt，调整 quantile_levels 到 [0.1, 0.9]。
- 针对 PerQuantileTabular/LinearStacker 的输入 shape 做检查或禁用。