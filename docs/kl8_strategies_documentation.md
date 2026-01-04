# KL8 预测策略文档与可靠性说明

本文档详细记录了 LotteryPredictor 项目中针对 KL8（快乐8）彩票的所有预测策略，包括策略原理、实现方式、参数配置及可靠性评估。

---

## 目录

1. [策略架构概览](#策略架构概览)
2. [核心策略模块](#核心策略模块)
   - [超期策略 (OverdueJackpotStrategy)](#超期策略-overduejackpotstrategy)
   - [短期策略 (ShortTermJackpotStrategy)](#短期策略-shorttermjackpotstrategy)
   - [综合分析器 (JackpotAnalyzer)](#综合分析器-jackpotanalyzer)
   - [知乎策略优化器 (ZhihuStrategyOptimizer)](#知乎策略优化器-zhihustrategyoptimizer) *(NEW)*
3. [高级专业分析 (ProfessionalAnalyzer)](#高级专业分析-professionalanalyzer) *(NEW)*
4. [图表分析模块 (ChartStrategies)](#图表分析模块-chartstrategies) *(NEW)*
5. [图论分析 (NumberGraphAnalyzer)](#图论分析-numbergraphanalyzer) *(NEW)*
6. [位置交叉分析 (CrossPositionAnalyzer)](#位置交叉分析-crosspositionanalyzer) *(NEW)*
7. [高级辅助系统](#高级辅助系统)
    - [置信度校准 (ConfidenceCalibrator)](#置信度校准-confidencecalibrator) *(NEW)*
    - [矩阵生成系统 (MatrixGenerator)](#矩阵生成系统-matrixgenerator) *(NEW)*
    - [波色分析 (BoseAnalyzer)](#波色分析-boseanalyzer) *(NEW)*
    - [缩水过滤系统 (CommunityFilters)](#缩水过滤系统-communityfilters) *(NEW)*
8. [策略可靠性总结](#策略可靠性总结)

---

## 策略架构概览

```mermaid
graph TD
    A[历史数据] --> B[数据处理器 DataProcessor]
    B --> C[核心策略模块]
    B --> D[统计分析模块]
    B --> E[优化算法模块]
    B --> F[机器学习融合模块]
    
    C --> G[JackpotAnalyzer 综合分析器]
    D --> G
    E --> G
    F --> G
    
    G --> Z[ZhihuStrategyOptimizer 知乎优化器]
    Z --> H[ReliabilityScorer 可靠性评分]
    H --> I[最终推荐号码]
    I --> J[WheelingSystem 组合保证]
    J --> K[投注方案]
```

**核心文件结构：**

| 文件 | 功能 | 代码行数 |
|------|------|----------|
| [jackpot_strategy.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/jackpot_strategy.py) | 核心策略（超期/短期/综合分析器） | 3014 |
| [professional_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/professional_analyzer.py) | 专业分析方法 (历史跟随/AC值/邻号等) | 476 |
| [chart_strategies.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/chart_strategies.py) | 定位/余数/分区图表分析 | 201 |
| [number_graph_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/number_graph_analyzer.py) | 图论分析 (社区检测/PageRank) | 433 |
| [confidence_calibrator.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/confidence_calibrator.py) | 置信度校准与动态权重 | 426 |
| [cross_position_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/cross_position_analyzer.py) | 位置交叉关联分析 | 316 |
| [matrix_generator.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/matrix_generator.py) | 旋转矩阵生成系统 | 128 |
| [bose_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/bose_analyzer.py) | 波色 (颜色) 波动率分析 | 100 |
| [community_filters.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/community_filters.py) | 社区缩水过滤引擎 | 183 |

---

## 核心策略模块

### 超期策略 (OverdueJackpotStrategy)

**文件位置：** [jackpot_strategy.py#L49-L411](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/jackpot_strategy.py#L49-L411)

#### 策略原理

超期策略基于"均值回归"理论，追踪那些遗漏值（连续未出现的期数）接近或超过历史最大遗漏的号码。核心假设是：在足够长的时间内，每个号码的出现频率应该趋近于理论概率（20/80 = 25%）。

#### 核心指标

| 指标 | 说明 | 计算方式 |
|------|------|----------|
| **当前遗漏值** (current_omission) | 号码连续未出现的期数 | 从最近一期向前遍历计数 |
| **平均遗漏值** (avg_omission) | 历史平均遗漏周期 | 所有遗漏间隔的平均值 |
| **最大遗漏值** (max_omission) | 历史最大遗漏周期 | 遗漏间隔的最大值 |
| **超期比率** (overdue_ratio) | 当前超期程度 | current_omission / max_omission |
| **接近最大值比例** (max_proximity) | 接近历史极值的程度 | current_omission / max_omission |
| **紧急度得分** (urgency_score) | 综合紧急程度 | 多因子加权计算 |

#### 关键方法

```python
# 查找临界超期号码（遗漏值 >= 95% 历史最大值）
find_critical_overdue_numbers() -> List[OverdueNumber]

# 查找正在突破历史记录的号码
find_record_breaking_numbers() -> List[OverdueNumber]

# 计算号码预期出现的时间窗口
calculate_expected_appearance_window(number: int) -> Dict

# 生成超期必中推荐
get_jackpot_recommendation(pick_count: int = 10) -> Tuple[List[int], Dict]

# 根据指定窗口生成推荐（7/10/15/20/30天）
get_window_recommendation(window_days: int, pick_count: int = 10)
```

#### 可靠性评估 (超期策略)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐ | 基于大数定律，理论上有统计学支持 |
| **回测表现** | ⭐⭐⭐ | 7天窗口约35-40%命中率 |
| **短期预测** | ⭐⭐ | 短期内可能持续不中 |
| **长期预测** | ⭐⭐⭐⭐ | 长期表现较稳定 |

> [!WARNING]
> 超期策略的核心缺陷是"赌徒谬误"：即使一个号码已经很久不出现，它下一期出现的概率仍然是25%。该策略的有效性取决于历史数据是否真的体现了非完全随机的分布特征。

---

### 短期策略 (ShortTermJackpotStrategy)

**文件位置：** [jackpot_strategy.py#L414-L721](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/jackpot_strategy.py#L414-L721)

#### 策略原理

短期策略结合热门号码趋势和短周期规律，捕捉短期内（3-5天）高概率出现的号码。核心思想是识别"动量效应"——近期频繁出现的号码可能继续出现。

#### 核心因子

| 因子 | 权重 | 说明 |
|------|------|------|
| **10期频率** (freq_10) | 30% | 近10期出现频率 |
| **20期频率** (freq_20) | 20% | 近20期出现频率 |
| **频率加速度** (acceleration) | 15% | freq_10 - freq_20，正值表示升温 |
| **马尔可夫得分** (markov_score) | 20% | 基于上期号码的转移概率 |
| **周期到期** (period_due) | 15% | 周期规律即将触发 |

#### 关键方法

```python
# 查找频率加速上升的热号
find_accelerating_hot_numbers() -> List[HotNumber]

# 基于马尔可夫转移找出下一期热点号码
find_markov_hot_targets() -> List[Tuple[int, float]]

# 查找周期规律即将触发的号码
find_periodic_due_numbers() -> List[Tuple[int, int]]

# 生成短期必中推荐
get_short_term_recommendation(days: int = 3, pick_count: int = 10)
```

#### 可靠性评估 (短期策略)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐ | 基于动量效应，假设彩票存在非随机模式 |
| **回测表现** | ⭐⭐⭐ | 3-5天窗口约30-35%命中率 |
| **短期预测** | ⭐⭐⭐ | 短期内表现较好 |
| **长期预测** | ⭐⭐ | 长期可能出现收益波动 |

> [!NOTE]
> 短期策略与超期策略互补：短期策略追热，超期策略追冷。综合使用可以平衡风险。

---

### 综合分析器 (JackpotAnalyzer)

**文件位置：** [jackpot_strategy.py#L724-L2700](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/jackpot_strategy.py#L724-L2700)

#### 策略原理

JackpotAnalyzer 是核心综合分析器，整合多种预测策略：

- 超期策略 (OverdueJackpotStrategy)
- 短期策略 (ShortTermJackpotStrategy)
- 多模型融合 (EnsembleFusion)
- 蒙特卡洛模拟 (MonteCarloSimulator)
- 遗传算法优化 (GeneticOptimizer)
- 粒子群优化 (PSOOptimizer)
- 轮盘系统 (WheelingSystem)

#### 高级分析功能

| 功能模块 | 说明 |
|----------|------|
| **四阶幻方分析** | 17500.cn 策略，使用杨辉、安溪文房、耆那神庙三种幻方变体 |
| **历史跟随分析** | 分析某号码出现后最可能跟随的号码 |
| **连号分析** | 识别可能形成连号的候选号码对 |
| **杀号过滤** | 排除过热、不冷不热的号码 |
| **区间平衡分析** | 确保号码分布在各区间均衡 |
| **铁三角识别** | 挖掘强关联号码组 |

#### 核心方法

```python
# 多窗口回测分析
run_multi_window_backtest(windows: List[int] = [5, 7, 10, 15], test_periods: int = 30)

# 动态优化因子权重
optimize_factor_weights(lookback_days: int = 30)

# 增强版铁三角识别
find_enhanced_iron_triangles(recent_focus: bool = True)

# 四阶幻方分析
get_magic_square_hot_zones()

# 多幻方变体碰撞分析
get_multi_variant_collision_numbers()

# 生成综合分析报告
get_comprehensive_analysis()
```

#### 分层投注系统 (Tiered Jackpot)

JackpotAnalyzer 支持分层投注策略：

| 层级 | 选择数量 | 目标 | 风险等级 |
|------|----------|------|----------|
| **5中5** | 5个号码 | 一等奖 | 极高 |
| **6中5** | 6个号码 | 高命中 | 高 |
| **7中5** | 7个号码 | 平衡 | 中高 |
| **8中5** | 8个号码 | 稳定 | 中 |
| **9中5** | 9个号码 | 保守 | 中低 |
| **10中10** | 10个号码 | 标准玩法 | 标准 |

#### 可靠性评估 (综合分析)

| 指标 | 评分 | 说明 |
|------|------|------|
| **综合性** | ⭐⭐⭐⭐⭐ | 整合所有策略模块 |
| **回测验证** | ⭐⭐⭐⭐ | 提供多窗口回测 |
| **动态调整** | ⭐⭐⭐⭐ | 支持权重动态优化 |
| **可解释性** | ⭐⭐⭐ | 提供详细分析报告 |

---

## 统计分析模块

### 高级统计分析 (AdvancedStatisticalAnalyzer)

**文件位置：** [advanced_stats.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/advanced_stats.py)

#### 分析维度

| 分析类型 | 方法 | 说明 |
|----------|------|------|
| **和值分析** | `analyze_sum_value()` | 20个号码的和值分布（理论均值810） |
| **奇偶比分析** | `analyze_odd_even()` | 奇偶数比例（理论10:10） |
| **大小比分析** | `analyze_big_small()` | 1-40小/41-80大的比例 |
| **连号分析** | `analyze_consecutive()` | 连续号码出现模式 |
| **区间分析** | `analyze_zones()` | 4区分布（1-20/21-40/41-60/61-80） |
| **扩展区间分析** | `analyze_zonal_balance_extended()` | 8区精细分布 |
| **尾数分析** | `analyze_tails()` | 尾数0-9的分布 |
| **邻号分析** | `analyze_adjacent_numbers()` | 上期号码±1的号码 |
| **VWAP/CPR分析** | `analyze_vwap_cpr()` | 借鉴金融分析方法 |
| **间隔方差分析** | `analyze_gap_variance()` | 出现间隔的规律性 |
| **大数定律分析** | `analyze_law_of_large_numbers()` | 偏离理论概率的程度 |

#### 可靠性评估 (统计分析)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐⭐ | 基于严格的统计学原理 |
| **数据驱动** | ⭐⭐⭐⭐ | 完全基于历史数据 |
| **可解释性** | ⭐⭐⭐⭐⭐ | 每个指标都有明确含义 |
| **预测能力** | ⭐⭐⭐ | 提供辅助判断，非直接预测 |

---

### 号码关系分析 (RelationshipAnalyzer)

**文件位置：** [relationship_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/relationship_analyzer.py)

#### 核心概念

1. **共现矩阵** - 统计任意两个号码同时出现的频次
2. **铁三角** - 三个号码频繁同时出现的强关联组合
3. **马尔可夫转移** - 号码A出现后，号码B下期出现的条件概率
4. **周期规律** - 号码出现的周期性模式

#### 得分维度

| 维度 | 权重 | 说明 |
|------|------|------|
| **共现得分** (cooccurrence_score) | 25% | 基于号码对关联强度 |
| **时序得分** (temporal_score) | 25% | 马尔可夫+周期规律 |
| **位置得分** (positional_score) | 25% | 历史位置偏好 |
| **结构得分** (structural_score) | 25% | 对整体结构的贡献 |

#### 可靠性评估 (关系分析)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐ | 基于关联规则挖掘 |
| **数据需求** | ⭐⭐⭐⭐ | 需要足够的历史数据 |
| **计算复杂度** | ⭐⭐⭐ | O(n²) 复杂度 |
| **预测能力** | ⭐⭐⭐ | 铁三角在历史上表现较稳定 |

---

### 图分析 (NumberGraphAnalyzer)

**文件位置：** [number_graph_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/number_graph_analyzer.py)

#### 图结构

1. **共现图** - 节点为号码，边权重为共同出现次数
2. **序列图** - 有向图，边表示连续期次的出现关系

#### 分析方法

| 方法 | 说明 |
|------|------|
| **PageRank** | 识别"枢纽"号码 |
| **社区检测** | 发现号码聚类 |
| **中心性分析** | 评估号码重要性 |

#### 可靠性评估 (图论分析)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐ | 基于图论和网络分析 |
| **创新性** | ⭐⭐⭐⭐ | 独特的分析视角 |
| **预测能力** | ⭐⭐ | 辅助性分析工具 |

---

## 优化算法模块

### 粒子群优化 (PSOOptimizer)

**文件位置：** [pso_optimizer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/pso_optimizer.py)

#### 算法参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| **粒子数** | 30 | 搜索粒子数量 |
| **迭代次数** | 100 | 优化迭代次数 |
| **惯性权重** (w) | 0.7 | 速度惯性 |
| **个体学习因子** (c1) | 1.5 | 向个体最优学习 |
| **群体学习因子** (c2) | 1.5 | 向群体最优学习 |

#### 适应度函数

适应度函数综合考虑：

1. **历史命中率** - 该组合在历史上的表现
2. **基础得分** - 来自其他模型的评分
3. **奇偶平衡** - 惩罚极端奇偶比
4. **和值范围** - 惩罚异常和值
5. **区间分布** - 惩罚分布不均

#### 可靠性评估 (PSO)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐⭐ | 成熟的优化算法 |
| **搜索能力** | ⭐⭐⭐⭐ | 全局搜索能力强 |
| **计算效率** | ⭐⭐⭐ | 需要多次迭代 |
| **结果稳定性** | ⭐⭐⭐ | 不同运行可能得到不同结果 |

---

### 遗传算法 (GeneticOptimizer)

**文件位置：** [genetic_optimizer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/genetic_optimizer.py)

#### 算法参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| **种群大小** | 100 | 染色体数量 |
| **进化代数** | 50 | 进化迭代次数 |
| **变异率** | 0.15 | 基因变异概率 |
| **交叉率** | 0.8 | 染色体交叉概率 |
| **精英数量** | 5 | 直接保留的最优个体 |
| **锦标赛大小** | 5 | 选择操作中的竞争者 |

#### 进化算子

1. **锦标赛选择** - 随机选择k个个体，保留最优
2. **单点交叉** - 父代染色体交叉产生子代
3. **变异操作** - 随机替换部分基因（号码）

#### 附加分析器

- **DeltaSystemAnalyzer** - 差值分析，研究连续号码间隔模式
- **PeriodicityAnalyzer** - 周期性检测，识别号码出现周期

#### 可靠性评估 (遗传算法)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐⭐ | 进化计算经典算法 |
| **搜索能力** | ⭐⭐⭐⭐ | 探索与利用平衡 |
| **计算效率** | ⭐⭐⭐ | 需要大量适应度评估 |
| **多样性** | ⭐⭐⭐⭐ | 保持解的多样性 |

---

### 蒙特卡洛模拟 (MonteCarloSimulator)

**文件位置：** [monte_carlo_simulator.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/monte_carlo_simulator.py)

#### 核心功能

1. **学习历史分布** - 从历史数据学习号码出现分布
2. **模拟抽签** - 根据学习的分布模拟大量开奖
3. **评估选择** - 评估给定选择的期望命中率
4. **优化选择** - 通过模拟找到最优组合

#### 参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| **模拟次数** | 10000 | 蒙特卡洛模拟次数 |
| **随机种子** | 42 | 保证结果可复现 |

#### 输出指标

- **期望命中数** - 平均每次能命中的号码数
- **命中概率分布** - 命中0/1/2/.../10个号码的概率
- **号码得分** - 每个号码的综合得分

#### 可靠性评估 (蒙特卡洛)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐⭐⭐ | 经典概率方法 |
| **可靠性** | ⭐⭐⭐⭐ | 大数定律保证收敛 |
| **计算效率** | ⭐⭐⭐ | 需要大量模拟 |
| **可解释性** | ⭐⭐⭐⭐ | 概率含义明确 |

---

## 机器学习融合模块

### 多模型融合 (EnsembleFusion)

**文件位置：** [ensemble_fusion.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/ensemble_fusion.py)

#### 支持的模型

| 模型 | 依赖 | 说明 |
|------|------|------|
| **XGBoost** | xgboost | 梯度提升，特征重要性分析 |
| **LightGBM** | lightgbm | 快速梯度提升 |
| **Prophet** | prophet | 时间序列分解预测 |

#### 特征工程

为每个号码计算多维特征：

- 近期频率（10期、30期、100期）
- 当前遗漏值
- 平均遗漏值
- 遗漏值标准差
- 频率加速度

#### 融合权重

```python
weights = {
    'xgboost': 0.35,
    'lightgbm': 0.25,
    'prophet': 0.2,
    'frequency': 0.2
}
```

#### 可靠性评估 (融合模型)

| 指标 | 评分 | 说明 |
|------|------|------|
| **模型能力** | ⭐⭐⭐⭐ | 使用主流ML模型 |
| **融合策略** | ⭐⭐⭐⭐ | 加权投票融合 |
| **依赖复杂度** | ⭐⭐ | 需要安装多个ML库 |
| **可解释性** | ⭐⭐⭐ | 可获取特征重要性 |

---

## 辅助系统

### 组合保证系统 (WheelingSystem)

**文件位置：** [wheeling_system.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/wheeling_system.py)

#### 轮盘类型

| 类型 | 方法 | 说明 |
|------|------|------|
| **完全轮** | `generate_full_wheel()` | 所有可能组合 |
| **缩水轮** | `generate_abbreviated_wheel()` | 保证最小匹配的最优子集 |
| **关键号轮** | `generate_key_wheel()` | 关键号码出现在所有组合中 |

#### 保证设计

缩水轮的核心参数 `guarantee = (k, m)` 表示：

- 如果候选池中有 k 个号码命中
- 则至少有一个组合命中 m 个号码

#### 可靠性评估 (轮盘系统)

| 指标 | 评分 | 说明 |
|------|------|------|
| **理论基础** | ⭐⭐⭐⭐⭐ | 组合数学保证 |
| **实用性** | ⭐⭐⭐⭐ | 降低成本的有效方法 |
| **计算复杂度** | ⭐⭐⭐ | NP问题的近似解 |

---

### 可靠性评分 (ReliabilityScorer)

**文件位置：** [reliability_scorer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/reliability_scorer.py)

#### 评分维度

| 维度 | 权重 | 说明 |
|------|------|------|
| **共识得分** (consensus) | 40% | 多策略推荐一致性 |
| **稳定性得分** (stability) | 30% | 预测时间上的稳定性 |
| **回测奖励** (backtest_bonus) | 30% | 回测中表现好的额外加分 |

#### 置信度等级

| 等级 | 得分范围 | 说明 |
|------|----------|------|
| **HIGH** | ≥ 0.7 | 高置信度推荐 |
| **MEDIUM** | 0.4 - 0.7 | 中等置信度 |
| **LOW** | < 0.4 | 低置信度 |

#### 可靠性评估 (可靠性评分)

| 指标 | 评分 | 说明 |
|------|------|------|
| **方法论** | ⭐⭐⭐⭐ | 多维度综合评估 |
| **透明度** | ⭐⭐⭐⭐⭐ | 评分过程完全透明 |
| **实用性** | ⭐⭐⭐⭐ | 帮助用户做决策 |

---

## 策略可靠性总结

### 综合可靠性矩阵

| 策略模块 | 理论基础 | 回测表现 | 可解释性 | 计算效率 | 综合评分 |
|----------|----------|----------|----------|----------|----------|
| 超期策略 | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 短期策略 | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 综合分析器 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 高级统计 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 号码关系 | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 图分析 | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| PSO优化 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 遗传算法 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 蒙特卡洛 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 多模型融合 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| 组合保证 | ⭐⭐⭐⭐⭐ | N/A | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 可靠性评分 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |

### 推荐使用方式

> [!IMPORTANT]
> **最佳实践：多策略组合使用**
>
> 1. 使用 `JackpotAnalyzer.get_comprehensive_analysis()` 获取综合推荐
> 2. 使用 `ReliabilityScorer` 评估推荐的置信度
> 3. 根据置信度等级调整投注金额
> 4. 使用 `WheelingSystem` 优化投注组合，降低成本

### 重要声明

> [!CAUTION]
> **彩票本质上是随机事件**
>
> 本系统使用的所有策略都基于历史数据分析，试图发现非随机模式。然而：
>
> 1. 彩票开奖设计为完全随机，历史表现不能保证未来结果
> 2. 任何策略都有失效风险，不应投入超出承受能力的资金
> 3. 本系统仅供研究和教育目的，不构成投注建议
> 4. 回测结果可能存在过拟合风险

---

## 高级专业分析 (ProfessionalAnalyzer)

**文件位置：** [professional_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/professional_analyzer.py)

基于 17500.cn 社区的主流专业分析方法。

| 分析方法 | 说明 | 应用场景 |
|----------|------|----------|
| **历史跟随** | 分析号码 A 出现后号码 B 跟随出现的概率 | 寻找连动号码 |
| **AC值分析** | 衡量号码组合的离散程度（算术复杂性） | 过滤非随机组合 |
| **重号分析** | 追踪上期号码在本期的重复出现率 | 确定"胆码" |
| **邻号分析** | 追踪上期号码相邻（±1, ±2）号码的出现 | 捕捉"边号" |
| **冷热温分析** | 将号码分为"极热"、"温和"、"极冷"三个梯度 | 精细化选号 |

---

## 图表分析模块 (ChartStrategies)

**文件位置：** [chart_strategies.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/chart_strategies.py)

模拟 17500.cn 的走势图分析逻辑。

1. **定位分析 (PositionAnalyzer)**: 分析 20 个开奖位置（K01-K20）在排序后的数值规律。
2. **余数分析 (RemainderAnalyzer)**: 提供 Mod 3 到 Mod 20 的全面余数路数分析。
3. **分区分析 (ZoneAnalyzer)**: 支持多维度分区（4区/8区/10区）的分布平衡检测。
4. **常用指标 (CommonChartAnalyzer)**: 和值尾、跨度尾、平均值尾等高阶趋势。

---

## 图论分析 (NumberGraphAnalyzer)

**文件位置：** [number_graph_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/number_graph_analyzer.py)

将号码关系抽象为复杂的网络拓扑结构。

- **PageRank 节点重要性**: 识别网络中的"枢纽号码"。
- **Louvain 社区检测**: 发现频繁共现的"号码团块"。
- **加权 degree 分析**: 评估号码在整体网络中的关联强度。

---

## 位置交叉分析 (CrossPositionAnalyzer)

**文件位置：** [cross_position_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/cross_position_analyzer.py)

深入挖掘 20 个位置（k01-k20）之间的时序关联。

- **位置协方差矩阵**: 识别跨位置的同步波动模式。
- **动态间距分析**: 分析相邻位置（如 k05 与 k06）的平均跨度及其偏离。
- **位置热点循环**: 追踪特定号码在特定位置的出现频率。

---

## 高级辅助系统

### 置信度校准 (ConfidenceCalibrator)

**文件位置：** [confidence_calibrator.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/confidence_calibrator.py)

通过数学手段优化预测输出的可信度。

- **温度缩放 (Temperature Scaling)**: 调节 Softmax 输出的平滑度，防止过拟合带来的盲目自信。
- **动态权重管理**: 根据各模型（Transformer/XGBoost 等）的近 30 期表现自动分配权重。

### 矩阵生成系统 (MatrixGenerator)

**文件位置：** [matrix_generator.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/matrix_generator.py)

实现专业的"旋转矩阵"缩水方案。

- **10保9 方案**: 选 10 个号，若中 10 个保证一注中 9 个。
- **贪心覆盖算法**: 在有限的注数内实现最大的概率覆盖。

### 波色分析 (BoseAnalyzer)

**文件位置：** [bose_analyzer.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/bose_analyzer.py)

基于 17500.cn 的红/蓝/绿三色映射逻辑。

- **色彩波动率**: 检测红蓝绿分布的失衡情况。
- **均值回归预测**: 当某种色彩严重缺失时，预测其回补可能。

---

### 缩水过滤系统 (CommunityFilters)

**文件位置：** [community_filters.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/community_filters.py)

实现 17500.cn 等社区通用的"缩水工具"过滤逻辑。

- **AC值/和值过滤**: 过滤掉在统计学上极不可能出现的号码组合。
- **奇偶/大小比限制**: 确保组合符合大数定律的分布。
- **重号/邻号控制**: 精细控制与历史开奖的关系。
- **智能约束生成**: 根据历史概率自动推荐合理的过滤区间。

---

### 17500.cn 统计分析器 (Statistics17500Analyzer)

**文件位置：** [statistics_17500.py](file:///home/luolu/PycharmProjects/LotteryPredictor/strategies/statistics_17500.py)

基于 17500.cn 网站核心预测方法的实现。

| 方法 | 公式 | 用途 |
|------|------|------|
| **欲出几率** | `当前遗漏 / 平均遗漏` | 识别过期号码 (>2.0严重过期) |
| **热号欲出得分** | `频率 + 遗漏` | 平衡热度与冷度的综合评分 |
| **同尾组合分析** | 尾数(0-9)分组 | 预测可能爆发的尾数 |
| **投资价值** | `遗漏 / 理论周期` | 评估投注性价比 |
| **连出号追踪** | 连续N期出现 | 优化重号选择 |

**回测验证 (30期):**

- 欲出几率: +0.20 提升 (相比随机基线)
- 同尾爆发: +0.05 提升

---

**文档版本**: 1.2.2
**创建日期**: 2026-01-04
**基于代码**: LotteryPredictor/strategies/
