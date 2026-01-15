# Release Notes v1.5.3

**发布日期**: 2026-01-15

## 🎯 新增功能

### 必中组合策略 (Guaranteed Coverage Strategy)
- 新增 `generate_coverage_strategy()` 方法
- 智能轮盘覆盖系统 (Smart Wheeling)
- 支持 Pick 10 保证 2/10 命中
- 支持 Pick 4 保证 3/4 命中
- 自动融合超期号码 + 短期热号 + 频率分析

### 区间热度追踪分析 (Zone Heat Analysis)
- 新增 `get_zone_heat_analysis()` 方法
- 追踪四区间 (1-20, 21-40, 41-60, 61-80) 热度变化
- 自动识别升温/降温/稳定状态
- 动态分配建议 (基于热度自动调整区间配额)

## 🔧 优化改进

### 连号分析增强
- 连号相邻号码权重从 0.4 提升至 0.8
- 根据数据分析，连号平均每期出现 4.8 个，需要更高权重

### 代码集成
- 集成 `CoveringDesignGenerator` 覆盖设计生成器
- 优化 `AdvancedLotteryAnalyzer` 初始化逻辑

## 📊 技术细节

### 必中组合策略工作流程
```
1. 选择号码池 (默认25个)
   - Top 10 超期号码
   - Top 10 短期热号
   - 补充半热号码 (频率排序)

2. 生成轮盘组合
   - Wheel A: Pick 10, 保证 2/10 (平衡覆盖)
   - Wheel B: Pick 4, 保证 3/4 (高保障)

3. 返回统计信息
   - 号码池大小
   - 保证命中说明
```

### 区间热度分析算法
```
1. 统计近10期各区间分布
2. 计算趋势 (后5期 vs 前5期)
3. 判断状态:
   - trend > 0.5: 升温 (heating)
   - trend < -0.5: 降温 (cooling)
   - 其他: 稳定 (stable)
4. 动态调整区间分配
```

## 📁 变更文件

- `strategies/jackpot_strategy.py` - 新增必中组合策略和区间热度分析
- `README.md` - 版本号更新至 v1.5.3

## ⬆️ 升级建议

直接更新即可，无破坏性变更。

```bash
git pull origin main
```

## 🔗 相关链接

- [GitHub Repository](https://github.com/luoolu/LotteryPredictor)
- [Previous Release v1.5.2](RELEASE_NOTES_v1.5.2.md)

---

**Full Changelog**: v1.5.2...v1.5.3
