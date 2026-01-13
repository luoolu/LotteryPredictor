# Release Notes - v1.5.2

**发布日期**: 2026-01-13  
**类型**: Bug Fix Release (补丁版本)

## 🐛 重要缺陷修复

本版本修复了 3 个可能影响预测准确性的关键错误：

### 1. ⚠️ CDM 分析器数据切片方向错误 (Critical)

**文件**: `strategies/cdm_analyzer.py`

**问题**: CDM (Compound-Dirichlet-Multinomial) 模型在拟合时使用 `head()` 获取数据，但由于 DataFrame 按最新在前排序，导致模型使用了最旧的数据而非最近的数据。

**影响**: CDM 模型预测基于过时数据，降低了预测准确性。

**修复**:

```python
# 修复前
df_recent = self.data.head(recent_window)

# 修复后  
df_recent = self.data.tail(recent_window)
```

**效果**: CDM 模型现在正确使用最近 N 期数据进行预测。

---

### 2. 🎯 对望号码定义不完整 (Medium)

**文件**: `strategies/trend_pattern_analyzer.py`

**问题**: 对望号（两位数字之和为 9）的定义不完整，遗漏了 54、63、72 三个有效号码。

**影响**: 对望号分析覆盖不全，可能错失部分有价值的模式。

**修复**:

```python
# 修复前
MIRROR_NUMBERS = [18, 27, 36, 45]

# 修复后
MIRROR_NUMBERS = [18, 27, 36, 45, 54, 63, 72]
```

**说明**:

- 18: 1+8=9 ✓
- 27: 2+7=9 ✓
- 36: 3+6=9 ✓
- 45: 4+5=9 ✓
- **54: 5+4=9 ✓** (新增)
- **63: 6+3=9 ✓** (新增)
- **72: 7+2=9 ✓** (新增)

---

### 3. 📄 报告生成条件逻辑错位 (Minor)

**文件**: `generate_enhanced_report.py`

**问题**: 均值尾分析、字头分析、尾数大小分析三个部分被错误地嵌套在 `has_math_filter` 条件块内，导致在某些情况下这些分析不会显示在报告中。

**影响**: 报告可能缺失部分走势分析内容。

**修复**: 将这三个分析段落移出条件块，使其始终被渲染。

---

## 📊 数据更新

- 更新 KL8 历史数据至 2026-01-13
- 新增 2026-01-13 预测报告
- 新增 `coverage_design.py` 模块 (覆盖设计/轮盘系统)

## ✅ 验证

- ✅ Python 语法检查通过
- ✅ 报告生成测试成功
- ✅ 所有修复已通过人工审查

## 📝 升级建议

**强烈推荐升级**: 本版本修复的 CDM 分析器错误可能严重影响预测准确性。

升级方法:

```bash
git pull origin main
git checkout v1.5.2
```

## 🔗 相关链接

- 完整变更: [v1.5.1...v1.5.2](https://github.com/luoolu/LotteryPredictor/compare/v1.5.1...v1.5.2)
- 问题追踪: 代码审查发现

---

**致谢**: 感谢代码审查过程中发现的这些问题。
