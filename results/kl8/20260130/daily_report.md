# KL8 今日完整报告（AutoGluon TimeSeries 深度重构版）
*生成日期: 2026-01-30*

## 1. 数据更新
- 数据源: https://data.17500.cn/kl8_asc.txt
- 记录数: 1850
- 最新期号/日期: 2026029 / 2026-01-29
- 数据文件: `data/kl8/kl8_data.csv`, `data/kl8/kl8_2026-01-29.csv`

## 2. AutoGluon TimeSeries 全流程（深度模式）
- 入口: `strategies/advanced_autogluon_predictor.py::run_full_advanced_experiment`
- time_limit_multiplier: 3.0（深度）
- 预设: fast_training / medium_quality / high_quality / best_quality
- 输出:
  - `results/kl8/20260130/advanced_report.txt`
  - `results/kl8/20260130/advanced_predictions.json`
  - `results/kl8/20260130/model_analysis.json`

### 2.1 AutoGluon 推荐号码
- **autogluon_10**: [4, 9, 17, 28, 51, 58, 67, 71, 73, 75]
- **zhihu_10**: [2, 6, 17, 28, 40, 44, 51, 58, 73]
- **jackpot_10**: [17, 28, 32, 33, 58, 61, 62, 63, 67, 73]
- **fusion_10**: [17, 28, 33, 51, 58, 62, 67, 71, 73, 75]
- **conservative_10**: [4, 9, 17, 28, 51, 58, 67, 71, 73, 75]
- **aggressive_10**: [4, 9, 17, 28, 51, 58, 67, 71, 73, 75]
- **core_5**: [17, 51, 58, 67, 73]
- **fusion_9**: [17, 28, 33, 51, 58, 62, 67, 71, 73]
- **fusion_8**: [17, 28, 33, 51, 58, 62, 67, 73]
- **fusion_7**: [17, 28, 33, 51, 58, 67, 73]
- **fusion_6**: [17, 28, 51, 58, 67, 73]
- **fusion_5**: [17, 28, 58, 67, 73]

## 3. 分级优化报告（综合策略）
- 报告路径: `results/kl8/20260130/tiered_jackpot_optimization_report.md`
- 十中十: [5, 12, 36, 38, 41, 53, 56, 63, 64, 73]
- 九中九:  [5, 10, 24, 34, 41, 42, 70, 73, 78]
- 八中八:  [5, 12, 17, 23, 34, 35, 48, 51]
- 七中七:  [5, 17, 34, 35, 51, 70, 73]
- 六中六:  [28, 31, 42, 45, 67, 70]
- 五中五:  [10, 42, 70, 73, 78]

## 4. 已解决的问题 & 影响
- 频率推断由 `ns` 修复为日频 `D`（使用 Date 构造日序列并补齐缺失日）。
- Chronos 量化范围已统一到 0.1-0.9，避免预测截断。
- AutoETS 已通过显式超参数配置排除，不再发生全量失败回退。
- PerQuantileTabular / LinearStacker 已在 ensemble 对比阶段过滤，避免 shape mismatch。

## 5. 下一步优化建议
- 若需恢复 0.05/0.95 分位，需为 Chronos 单独建模或改用支持更广分位的模型集合。
- 评估缺失日补齐对命中率的影响，必要时引入节假日/停开日特征。