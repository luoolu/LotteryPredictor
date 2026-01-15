# KL8 Lottery Prediction System

基于深度学习和统计分析的KL8彩票预测系统，集成多种先进策略与优化算法。

![Version](https://img.shields.io/badge/version-v1.5.4-blue)
![Python](https://img.shields.io/badge/python-3.8+-green)
![License](https://img.shields.io/badge/license-Educational-orange)

## ✨ 核心特性

### 🎯 预测策略

- **超期必中策略** (OverdueJackpotStrategy) - 追踪严重超期号码
- **短期必中策略** (ShortTermJackpotStrategy) - 捕捉短期高概率号码
- **知乎策略优化器** (ZhihuStrategyOptimizer) - 冷热比例/奇偶平衡/尾数分散/区间覆盖
- **高级分析组合** ⭐NEW
  - **波色分析** (BoseAnalyzer) - 颜色波动率分析
  - **幻方变体** (MagicSquare) - 杨辉/安溪文房/耆那神庙
  - **图论分析** (NumberGraph) - 社区检测与PageRank
  - **置信度校准** (ConfidenceCalibrator) - 动态调整预测置信度

### 🧠 高级分析

- **多模型融合** (EnsembleFusion) - LSTM/Transformer/GRU/Prophet
- **粒子群优化** (PSOOptimizer) - 智能参数优化
- **遗传算法** (GeneticOptimizer) - 进化式组合搜索
- **蒙特卡洛模拟** (MonteCarloSimulator) - 概率模拟
- **组合保证系统** (WheelingSystem) - 轮盘覆盖优化

### 📊 统计分析

- **高级统计分析器** (AdvancedStatisticalAnalyzer) - 和值/奇偶/大小/连号/区间/尾数
- **高级彩票分析器** (AdvancedLotteryAnalyzer) - 热图/温度/Play-Skip/NODS
- **关系分析器** (RelationshipAnalyzer) - 铁三角/号码团/高频对子

## 🚀 快速开始

### 生成预测报告

```bash
cd /home/luolu/PycharmProjects/LotteryPredictor
python generate_enhanced_report.py
```

报告将保存到: `results/kl8/{YYYYMMDD}/tiered_jackpot_optimization_report.md`

### 获取最新数据

```bash
python fetch_lottery_data.py
```

## 📁 项目结构

```
LotteryPredictor/
├── config.py                      # 配置文件
├── data_processor.py              # 数据处理器
├── generate_enhanced_report.py    # 主程序：生成增强报告
├── fetch_lottery_data.py          # 数据获取脚本
├── README.md                      # 项目说明
├── requirements.txt               # 依赖项
│
├── data/                          # 数据目录
│   └── kl8/
│       ├── kl8_data.csv           # 历史开奖数据 (1821+ records)
│       └── rangeK01k20.md         # 号码范围说明
│
├── docs/                          # 文档目录
│   └── kl8_strategies_documentation.md  # 策略详细文档
│
├── strategies/                    # 策略模块
│   ├── jackpot_strategy.py        # 核心策略 (2818 lines)
│   ├── zhihu_strategy_optimizer.py # 知乎策略优化器 ⭐NEW
│   ├── advanced_stats.py          # 高级统计分析
│   ├── advanced_lottery_analyzer.py # 高级彩票分析
│   ├── ensemble_fusion.py         # 多模型融合
│   ├── pso_optimizer.py           # 粒子群优化
│   ├── genetic_optimizer.py       # 遗传算法
│   ├── monte_carlo_simulator.py   # 蒙特卡洛模拟
│   ├── wheeling_system.py         # 组合保证系统
│   ├── relationship_analyzer.py   # 号码关系分析
│   ├── external_features.py       # 外部特征 (日历/农历/节假日)
│   ├── ReliabilityScorer.py       # 可靠性评分
│   └── trend_pattern_analyzer.py  # 17500.cn 走势图分析 ⭐NEW
│
└── results/                       # 结果目录
    └── kl8/{YYYYMMDD}/
        └── tiered_jackpot_optimization_report.md
```

## 🎲 分级投注方案

系统生成6个分级方案，适应不同风险偏好：

| 方案 | 选号数 | 适用场景 | 建议窗口 | 理论赔率 |
|------|--------|----------|----------|----------|
| 💎 十中十 | 10 | 追求高命中率 | 3-5天 | 较低 |
| 🥇 九中九 | 9 | 平衡型投注 | 5-7天 | 中等 |
| 🥈 八中八 | 8 | 覆盖型投注 | 7-10天 | 中高 |
| 🥉 七中七 | 7 | 核心号码追踪 | 7-10天 | 高 |
| 🎯 六中六 | 6 | 进阶玩法 | 10-15天 | 较高 |
| ⭐ 五中五 | 5 | 高风险高回报 | 15-20天 | 最高 |

## 📊 知乎策略优化 (NEW)

基于知乎文章《普通人也能学会的彩票中奖技巧》的核心方法：

| 策略 | 描述 | 目标比例 |
|------|------|----------|
| 冷热号码分析 | 基于遗漏期数动态分类 | 冷:热 ≈ 3:2 |
| 奇偶平衡 | 避免全奇/全偶 | 3:2 或 2:3 或 5:5 |
| 尾数分散 | 选择不同尾数 | 覆盖7+个尾数 |
| 区间覆盖 | 四区均匀分布 | 每区至少1个 |

**理性投注建议：**

- 💰 每期投注金额不应超过月收入的10%
- 🎂 避免使用生日号码（1-31）
- 📊 保持投注记录，定期评估策略效果
- 🎯 考虑二等奖而非仅追求头奖

## 🔬 系统架构

### 综合分析流程

```mermaid
graph TD
    A[历史数据] --> B[数据处理器]
    B --> C1[超期策略]
    B --> C2[短期策略]
    B --> C3[多模型融合]
    B --> C4[高级统计]
    
    C1 --> D[JackpotAnalyzer]
    C2 --> D
    C3 --> D
    C4 --> D
    
    D --> E[ZhihuStrategyOptimizer]
    E --> F[最终推荐]
    F --> G[分级方案]
```

### 动态权重优化

系统自动优化7个核心因子权重：

| 因子 | 权重 | 说明 |
|------|------|------|
| overdue | 0.22 | 超期策略 |
| short_term | 0.18 | 短期热号 |
| consensus | 0.18 | 多策略共识 |
| iron_triangles | 0.12 | 铁三角关联 |
| zhihu_optimization | 0.12 | 知乎策略优化 ⭐NEW |
| zone_balance | 0.10 | 区间平衡 |
| consecutive | 0.08 | 连号分析 |

## 💻 系统要求

- Python 3.8+
- NumPy, Pandas, SciPy
- 4GB+ RAM
- (可选) CUDA GPU for deep learning models

## 📦 安装

```bash
# 克隆仓库
git clone https://github.com/luoolu/LotteryPredictor.git
cd LotteryPredictor

# 安装依赖
pip install -r requirements.txt
```

## 🔧 配置

编辑 `config.py` 自定义路径和参数：

```python
DATA_DIR = "data/kl8"
OUTPUT_DIR = "results/kl8"
NUMBER_COLUMNS = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
```

## 📈 性能指标

### 回测验证结果

| 窗口 | 平均命中 | 基线 | 提升 | 完美率 |
|------|---------|------|------|--------|
| 7天 | 8.80/10 | 8.67 | +0.13 | 20.0% |
| 10天 | 9.50/10 | 9.44 | +0.06 | 55.0% |
| 15天 | 9.90/10 | 9.87 | +0.03 | 90.0% |

**推荐窗口**: 7-10天

## 📚 文档

详细策略说明请查看：

- [KL8策略文档](docs/kl8_strategies_documentation.md)
- [知乎策略优化器](strategies/zhihu_strategy_optimizer.py)

## 🔄 版本历史

### v1.5.3 (2026-01-15) - Current

- 🎯 **必中组合策略**: 新增智能轮盘覆盖系统 (Smart Wheeling)，支持 Pick 10 保证 2/10 命中
- 📊 **区间热度追踪**: 动态追踪四区间热度变化，自动识别升温/降温趋势
- ⚡ **连号分析增强**: 连号权重从 0.4 提升至 0.8，更准确捕捉连号模式

### v1.5.2 (2026-01-13)

- 🛠️ 关键 Bug 修复
- 📝 文档更新

### v1.5.1 (2026-01-12)

- 🔧 稳定性改进

### v1.5.0 (2026-01-11)

- ✨ 综合投注顾问集成
- 🐛 遗漏显示 Bug 修复

### v1.3.0 (2026-01-02)

- ✨ **17500.cn 走势图集成**: 升平降趋势、对子号/对望号、均值尾、字头分析、尾数大小走势
- 📈 **集成 17500.cn 扩展统计**: 同号分析、同尾分析、热号欲出分析
- 🧩 **JackpotAnalyzer 强化**: 深度整合走势图分析因子，提供更精准的号码推荐

### v1.2.1 (2026-01-02)

- 🛡️ **策略合理性审查**: 确认所有核心预测算法（超期/短期/回测）的有效性
- 🎨 **波色分析修复**: 解决 BoseAnalyzer 初始化缺失导致的 AttributeError
- 🔢 **类型安全优化**: 修正统计报告中 `np.int64` 类型溢出/显示异常问题
- 🧹 **代码质量提升**: 移除重复的异常处理块及重复的 return 语句

### v1.2.0 (2026-01-01)

- ✨ 集成 10+ 高级预测模块（波色、图论、置信度校准等）
- 🎯 新增 17500.cn 四阶完美幻方分析（杨辉/安溪文房/耆那神庙）
- 💡 强化分层投注系统，支持 5中5 到 10中10 的全面覆盖
- ⚡ 优化动态权重分配系统（7因子优化版）
- 📊 全面重写策略文档，提升可解释性
- 🔧 修正冷热号码阈值（COLD_THRESHOLD: 10）

### V20260101 (2026-01-01)

### V1.0.0 (2025-12-06)

- 🎉 初始版本发布
- 核心策略实现（超期/短期）
- 多模型集成（LSTM/Transformer/GRU/Prophet）
- 高级分析模块

## ⚠️ 免责声明

**本项目仅用于教育和研究目的**

本系统使用先进的机器学习和统计模型分析历史彩票数据。彩票开奖是随机事件，历史表现不能保证未来结果。请理性投注，量力而行。

**彩票具有随机性，本分析仅供参考，请理性投注。**

## 📄 许可证

Educational and Research Use Only

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

- GitHub: [@luoolu](https://github.com/luoolu)
- Project: [LotteryPredictor](https://github.com/luoolu/LotteryPredictor)

---

**Version**: v1.5.4
**Last Updated**: 2026-01-15
**Data Records**: 1821+ historical draws  
**Strategies**: 15+ prediction modules
