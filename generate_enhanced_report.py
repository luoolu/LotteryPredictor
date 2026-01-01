#!/usr/bin/env python3
"""
Generate Enhanced Tiered Jackpot Optimization Report

Includes:
- Yesterday's prediction validation (hit rate analysis)
- Advanced analysis (HeatMap, Temperature, Play/Skip, NODS)
- Optimized tiered jackpot recommendations (10/10, 9/9, 8/8, 7/7)
- Strategy synthesis from Lotto-Craft and Lotterycodex

Author: LotteryPredictor
Date: 2025-12-15
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_processor import DataProcessor
from strategies.jackpot_strategy import JackpotAnalyzer
from strategies.advanced_lottery_analyzer import AdvancedLotteryAnalyzer
from strategies.advanced_stats import AdvancedStatisticalAnalyzer


def load_previous_predictions(date_str: str) -> dict:
    """Load predictions from previous report if available."""
    predictions = {}
    report_path = f"{config.OUTPUT_DIR}/kl8/{date_str}/tiered_jackpot_optimization_report.md"
    
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Parse selections for all tiers
        import re
        patterns = {
            '10_in_10': r'十中十方案.*?选号.*?\[([^\]]+)\]',
            '9_in_9': r'九中九方案.*?选号.*?\[([^\]]+)\]',
            '8_in_8': r'八中八方案.*?选号.*?\[([^\]]+)\]',
            '7_in_7': r'七中七方案.*?选号.*?\[([^\]]+)\]',
            '6_in_6': r'六中六方案.*?选号.*?\[([^\]]+)\]',
            '5_in_5': r'五中五方案.*?选号.*?\[([^\]]+)\]',
        }
        
        for tier, pattern in patterns.items():
            match = re.search(pattern, content, re.DOTALL)
            if match:
                nums_str = match.group(1)
                nums = [int(n.strip()) for n in re.findall(r'\d+', nums_str)]
                predictions[tier] = nums
    
    return predictions


def validate_predictions(predictions: dict, actual_draw: list) -> dict:
    """Validate predictions against actual draw."""
    results = {}
    
    for tier, predicted in predictions.items():
        hits = set(predicted) & set(actual_draw)
        results[tier] = {
            'predicted': predicted,
            'hits': sorted(list(hits)),
            'hit_count': len(hits),
            'total': len(predicted),
            'hit_rate': len(hits) / len(predicted) * 100 if predicted else 0
        }
    
    return results


def generate_enhanced_report():
    """Generate comprehensive tiered jackpot optimization report."""
    print("Loading data...")
    dp = DataProcessor()
    dp.load_data()
    
    print("Initializing analyzers...")
    jackpot_analyzer = JackpotAnalyzer(dp)
    print("Initializing analyzers...")
    jackpot_analyzer = JackpotAnalyzer(dp)
    advanced_analyzer = AdvancedLotteryAnalyzer(dp)
    stat_analyzer = AdvancedStatisticalAnalyzer(dp)
    
    today = datetime.now()
    today_str = today.strftime('%Y%m%d')
    yesterday = today - timedelta(days=1)
    yesterday_str = yesterday.strftime('%Y%m%d')
    
    # Run new optimization analyses
    print("Running optimization analyses...")
    
    # 1. Multi-window backtest (quick version with fewer periods for speed)
    print("  - Multi-window backtest...")
    backtest_results = jackpot_analyzer.run_multi_window_backtest(
        windows=[5, 7, 10, 15], test_periods=20
    )
    
    # 2. Dynamic weight optimization
    print("  - Optimizing factor weights...")
    optimized_weights = jackpot_analyzer.optimize_factor_weights(lookback_days=20)
    
    # 3. Enhanced iron triangle mining
    print("  - Mining iron triangles...")
    iron_triangles = jackpot_analyzer.find_enhanced_iron_triangles()
    
    print("Optimization analyses complete.")
    

    
    # Check if we can validate yesterday's predictions
    validation_results = None
    if len(dp.df) > 0:
        latest_draw_date = dp.df.iloc[0]['Date']
        if isinstance(latest_draw_date, str):
            latest_draw_date = pd.to_datetime(latest_draw_date)
        
        # Get actual draw numbers from latest draw
        actual_draw = [int(dp.df.iloc[0][f'k{str(i).zfill(2)}']) for i in range(1, 21)]
        
        # Try to load yesterday's predictions
        predictions = load_previous_predictions(yesterday_str)
        if predictions:
            validation_results = validate_predictions(predictions, actual_draw)
            print(f"Validated against draw from {latest_draw_date}")
    
    # Generate new recommendations
    print("Generating tiered jackpot recommendations...")
    
    # Get tiered selections (6 tiers: 10, 9, 8, 7, 6, 5)
    selection_10, analysis_10 = jackpot_analyzer.get_10_in_10_selection(window_days=5)
    selection_9, analysis_9 = jackpot_analyzer.get_9_in_9_selection(window_days=5)
    selection_8, analysis_8 = jackpot_analyzer.get_8_in_8_selection(window_days=7)
    selection_7, analysis_7 = jackpot_analyzer.get_7_in_7_selection(window_days=7)
    selection_6, analysis_6 = jackpot_analyzer.get_6_in_6_selection(window_days=10)
    selection_5, analysis_5 = jackpot_analyzer.get_5_in_5_selection(window_days=15)
    
    # Get short-term and overdue recommendations for contribution analysis
    short_term_rec, _ = jackpot_analyzer.short_term_strategy.get_short_term_recommendation(5, 20)
    overdue_rec, _ = jackpot_analyzer.overdue_strategy.get_window_recommendation(7, 20)
    short_term_set = set(short_term_rec)
    overdue_set = set(overdue_rec)
    
    # Helper function to count contributions
    def count_contributions(selection):
        short_count = len(set(selection) & short_term_set)
        overdue_count = len(set(selection) & overdue_set)
        return short_count, overdue_count
    
    # Get advanced analysis
    temps = advanced_analyzer.calculate_temperature_scores()
    signals = advanced_analyzer.calculate_play_skip_signals()
    nods = advanced_analyzer.calculate_nods()
    combined_recs = advanced_analyzer.get_combined_recommendations(20)
    
    # Calculate ticket scores for each tier
    ticket_score_10 = advanced_analyzer.calculate_ticket_score(selection_10)
    ticket_score_9 = advanced_analyzer.calculate_ticket_score(selection_9)
    ticket_score_8 = advanced_analyzer.calculate_ticket_score(selection_8)
    ticket_score_7 = advanced_analyzer.calculate_ticket_score(selection_7)
    ticket_score_6 = advanced_analyzer.calculate_ticket_score(selection_6)
    ticket_score_5 = advanced_analyzer.calculate_ticket_score(selection_5)
    
    # Get VWAP/CPR and Optimal Scheme
    vwap_cpr = stat_analyzer.analyze_vwap_cpr()
    optimal_scheme = jackpot_analyzer.get_optimal_betting_scheme()
    
    # Build report
    lines = [
        "# 🎯 KL8 分级头奖优化报告 (Enhanced)",
        f"*生成时间: {today.strftime('%Y-%m-%d %H:%M')}*",
        f"*目标窗口: 5-15天覆盖*",
        "",
        "---",
        "",
    ]
    
    # Validation Section (if available)
    if validation_results:
        lines.extend([
            "## 📊 昨日预测验证",
            "",
        ])
        
        for tier, result in validation_results.items():
            tier_name = {'10_in_10': '十中十', '9_in_9': '九中九', '8_in_8': '八中八'}.get(tier, tier)
            hit_rate = result['hit_rate']
            emoji = "✅" if hit_rate >= 50 else "❌" if hit_rate < 30 else "⚠️"
            
            lines.extend([
                f"### {tier_name} {emoji}",
                f"- 命中率: **{result['hit_count']}/{result['total']} ({hit_rate:.1f}%)**",
                f"- 命中号码: `{result['hits']}`" if result['hits'] else "- 命中号码: 无",
                "",
            ])
        
        lines.extend(["---", ""])
    
    # 10 in 10 Selection
    short_10, overdue_10 = count_contributions(selection_10)
    lines.extend([
        "## 💎 十中十方案 (10/10 Perfect)",
        "",
        f"**选号:** `{selection_10}`",
        "",
        f"- 策略: {analysis_10.get('strategy', 'Maximum Consensus')}",
        f"- 共识号码: {analysis_10.get('consensus_count', 0)}/10",
        f"- 铁三角号码: {analysis_10.get('iron_triangle_count', 0)}/10",
        f"- 🔥 短期热号: {short_10}/10",
        f"- ⏰ 超期号码: {overdue_10}/10",
        f"- 票面评分: {'⭐' * ticket_score_10['stars']}{'☆' * (5 - ticket_score_10['stars'])} ({ticket_score_10['total_score']:.2f})",
        f"- 和值: {ticket_score_10['sum_value']} {'✓' if 380 <= ticket_score_10['sum_value'] <= 430 else '✗'}",
        f"- 奇偶: {ticket_score_10['odd_count']}:{10 - ticket_score_10['odd_count']} {'✓' if 4 <= ticket_score_10['odd_count'] <= 6 else '✗'}",
    ])
    
    # Zone distribution
    zones = [0, 0, 0, 0]
    for n in selection_10:
        zones[(n-1) // 20] += 1
    lines.append(f"- 区间: {zones} {'✓' if all(z >= 1 for z in zones) else '✗'}")
    
    lines.extend(["", "---", ""])
    
    # 9 in 9 Selection
    short_9, overdue_9 = count_contributions(selection_9)
    lines.extend([
        "## 🥇 九中九方案 (9/9 High Stability)",
        "",
        f"**选号:** `{selection_9}`",
        "",
        f"- 策略: {analysis_9.get('strategy', 'Moderate Consensus')}",
        f"- 共识号码: {analysis_9.get('consensus_count', 0)}/9",
        f"- 热号数量: {analysis_9.get('hot_count', 0)}/9",
        f"- 🔥 短期热号: {short_9}/9",
        f"- ⏰ 超期号码: {overdue_9}/9",
        f"- 票面评分: {'⭐' * ticket_score_9['stars']}{'☆' * (5 - ticket_score_9['stars'])} ({ticket_score_9['total_score']:.2f})",
        "",
        "---",
        "",
    ])
    
    # 8 in 8 Selection
    short_8, overdue_8 = count_contributions(selection_8)
    lines.extend([
        "## 🥈 八中八方案 (8/8 Base Coverage)",
        "",
        f"**选号:** `{selection_8}`",
        "",
        f"- 策略: {analysis_8.get('strategy', 'Core Hot + Overdue')}",
        f"- 热号数量: {analysis_8.get('hot_count', 0)}/8",
        f"- 超期号码: {analysis_8.get('overdue_count', 0)}/8",
        f"- 🔥 短期热号: {short_8}/8",
        f"- ⏰ 超期号码: {overdue_8}/8",
        f"- 票面评分: {'⭐' * ticket_score_8['stars']}{'☆' * (5 - ticket_score_8['stars'])} ({ticket_score_8['total_score']:.2f})",
        "",
        "---",
        "",
    ])
    
    # 7 in 7 Selection
    short_7, overdue_7 = count_contributions(selection_7)
    lines.extend([
        "## 🥉 七中七方案 (7/7 Core Selection)",
        "",
        f"**选号:** `{selection_7}`",
        "",
        f"- 策略: {analysis_7.get('strategy', 'Core Selection from 8-in-8')}",
        f"- 🔥 短期热号: {short_7}/7",
        f"- ⏰ 超期号码: {overdue_7}/7",
        f"- 票面评分: {'⭐' * ticket_score_7['stars']}{'☆' * (5 - ticket_score_7['stars'])} ({ticket_score_7['total_score']:.2f})",
        "",
        "---",
        "",
    ])
    
    # 6 in 6 Selection
    short_6, overdue_6 = count_contributions(selection_6)
    lines.extend([
        "## 🎯 六中六方案 (6/6 Zone Balanced)",
        "",
        f"**选号:** `{selection_6}`",
        "",
        f"- 策略: {analysis_6.get('strategy', 'Zone-Balanced Distribution')}",
        f"- 覆盖区间: {analysis_6.get('covered_zones', 3)}/4",
        f"- 🔥 短期热号: {short_6}/6",
        f"- ⏰ 超期号码: {overdue_6}/6",
        f"- 票面评分: {'⭐' * ticket_score_6['stars']}{'☆' * (5 - ticket_score_6['stars'])} ({ticket_score_6['total_score']:.2f})",
        "",
        "---",
        "",
    ])
    
    # 5 in 5 Selection
    short_5, overdue_5 = count_contributions(selection_5)
    lines.extend([
        "## ⭐ 五中五方案 (5/5 Precision)",
        "",
        f"**选号:** `{selection_5}`",
        "",
        f"- 策略: {analysis_5.get('strategy', 'Maximum Consensus + Critical Overdue')}",
        f"- 高共识号码: {analysis_5.get('consensus_count', 0)}/5",
        f"- 临界号码: {analysis_5.get('critical_count', 0)}/5",
        f"- 🔥 短期热号: {short_5}/5",
        f"- ⏰ 超期号码: {overdue_5}/5",
        f"- 票面评分: {'⭐' * ticket_score_5['stars']}{'☆' * (5 - ticket_score_5['stars'])} ({ticket_score_5['total_score']:.2f})",
        "",
        "---",
        "",
    ])
    
    # Advanced Analysis Section
    lines.extend([
        "## 🌡️ 高级分析 (Lotto-Craft/Lotterycodex策略)",
        "",
        "### 温度指标 Top 10 (Temperature Scores)",
        "",
        "| 号码 | 温度 | Play/Skip | 遗漏(NODS) |",
        "|------|------|-----------|------------|",
    ])
    
    top_temps = sorted(temps.items(), key=lambda x: x[1], reverse=True)[:10]
    for num, temp in top_temps:
        signal = signals.get(num, 'SKIP')
        signal_emoji = "🟢" if signal == "PLAY" else "🔴"
        nod = nods.get(num, 0)
        lines.append(f"| {num} | {temp:.3f} | {signal_emoji} {signal} | {nod} |")
    
    # VWAP & CPR Analysis
    try:
        vwap_scores = vwap_cpr['vwap_scores']
        top_vwap = sorted(vwap_scores.keys(), key=lambda x: vwap_scores[x], reverse=True)[:5]
        lines.extend([
            "",
            "### 📈 VWAP & CPR 中枢分析",
            "",
            f"- **VWAP强力推荐:** `{', '.join(map(str, top_vwap))}`",
            "- *该策略结合成交量（频率）加权，识别具备向上突破动量的号码。*",
        ])
    except Exception:
        pass
    
    # New Statistical Insights
    try:
        gap_scores = stat_analyzer.analyze_gap_variance()
        lln_scores = stat_analyzer.analyze_law_of_large_numbers()
        
        lines.extend([
            "",
            "### 📉 统计洞察 (Statistical Insights)",
            "",
            "**高确定性号码 (Low Gap Variance):**",
            "> 节奏稳定，预测性强",
        ])
        top_predictable = sorted(gap_scores.items(), key=lambda x: x[1], reverse=True)[:8]
        lines.append(f"`{[x[0] for x in top_predictable]}`")
        
        lines.extend([
            "",
            "**价值回归号码 (LLN Regression):**",
            "> 历史上出现次数显著偏低，理论上需回归",
        ])
        top_lln = sorted(lln_scores.items(), key=lambda x: x[1], reverse=True)[:8]
        lines.append(f"`{[x[0] for x in top_lln]}`")
    except Exception as e:
        print(f"Error generating statistical insights: {e}")

    
    lines.extend([
        "",
        "### PLAY信号号码",
        "",
    ])
    play_nums = sorted([n for n, s in signals.items() if s == 'PLAY'])
    lines.append(f"共 **{len(play_nums)}** 个号码处于PLAY状态: `{play_nums[:20]}...`" if len(play_nums) > 20 else f"共 **{len(play_nums)}** 个: `{play_nums}`")
    
    lines.extend([
        "",
        "### 综合推荐 (20选号)",
        "",
        f"**号码:** `{combined_recs}`",
        "",
        "---",
        "",
    ])
    
    # NEW: Multi-Window Backtest Results
    lines.extend([
        "## 📊 多窗口回测验证 (Multi-Window Backtest)",
        "",
    ])
    
    if backtest_results and 'windows' in backtest_results:
        lines.append("| 窗口 | 平均命中 | 基线 | 提升 | 完美率 |")
        lines.append("|------|---------|------|------|--------|")
        for window, res in backtest_results['windows'].items():
            lines.append(f"| {window}天 | {res['avg_hits_10']:.2f}/10 | {res['random_baseline']:.2f} | {res['improvement']:+.2f} | {res['perfect_rate']*100:.1f}% |")
        
        if 'summary' in backtest_results:
            lines.append(f"\n> 🎯 **推荐窗口**: {backtest_results['summary']['recommendation']}")
    
    lines.extend(["", "---", ""])
    
    # NEW: Dynamic Weight Distribution
    lines.extend([
        "## ⚖️ 动态权重分布 (Optimized Factor Weights)",
        "",
    ])
    
    top_weights = sorted(optimized_weights.items(), key=lambda x: x[1], reverse=True)[:8]
    lines.append("| 因子 | 权重 |")
    lines.append("|------|------|")
    for factor, weight in top_weights:
        lines.append(f"| {factor} | {weight:.3f} |")
    
    lines.extend(["", "---", ""])
    
    # NEW: Enhanced Iron Triangles
    lines.extend([
        "## 🔺 增强铁三角分析 (Enhanced Iron Triangles)",
        "",
    ])
    
    if iron_triangles:
        # Emerging triangles
        if iron_triangles.get('emerging_triangles'):
            lines.append("### 新兴铁三角 (近30期)")
            lines.append("")
            for tri in iron_triangles['emerging_triangles'][:5]:
                lines.append(f"- `{tri['numbers']}` (共现{tri['count']}次)")
            lines.append("")
        
        # Strong cliques
        if iron_triangles.get('strong_cliques'):
            lines.append("### 强关联号码团 (4+号码)")
            lines.append("")
            for clique in iron_triangles['strong_cliques'][:3]:
                lines.append(f"- `{clique['numbers']}` (强度: {clique['strength']})")
            lines.append("")
        
        # High frequency pairs
        if iron_triangles.get('high_frequency_pairs'):
            lines.append("### 高频对子 Top 10")
            lines.append("")
            pairs_str = ", ".join([f"{p['pair']}" for p in iron_triangles['high_frequency_pairs'][:10]])
            lines.append(f"`{pairs_str}`")
            lines.append("")
    
    lines.extend(["---", ""])
    
    lines.extend([
        "## 📖 中奖规则深度分析 (Winning Rule Analysis)",
        "",
        "- **选十玩法**: 包含【选十中零】保本奖（2元），适合追求极高回报且有底线保护的投注。",
        "- **选七玩法**: 概率与奖金平衡度最高，【选七中零】/【选七中四】至【选七中七】均有奖，收益稳健。",
        "- **胆拖投注**: 通过固定核心胆码减少组合数，可显著降低投注成本，提高资金使用效率。",
        "",
        "---",
        "",
        "## 🏆 推荐最优投注方案 (Optimal Betting Scheme)",
        "",
        "### 1. 冲击大奖型 (选十单式)",
        f"- **目标**: {optimal_scheme['jackpot_focus']['roi_expectation']}",
        f"- **号码**: `{optimal_scheme['jackpot_focus']['numbers']}`",
        f"- **风险等级**: {optimal_scheme['jackpot_focus']['risk']}",
        "",
        "### 2. 稳健收益型 (选七单式)",
        f"- **目标**: {optimal_scheme['stability_focus']['roi_expectation']}",
        f"- **号码**: `{optimal_scheme['stability_focus']['numbers']}`",
        f"- **风险等级**: {optimal_scheme['stability_focus']['risk']}",
        "",
        "### 3. 高性价比型 (选五胆拖 4胆12拖)",
        f"- **目标**: {optimal_scheme['cost_optimized']['roi_expectation']}",
        f"- **胆码 (Dans)**: `{optimal_scheme['cost_optimized']['dans']}`",
        f"- **拖码 (Tuos)**: `{optimal_scheme['cost_optimized']['tuos']}`",
        f"- **风险等级**: {optimal_scheme['cost_optimized']['risk']}",
        "",
        "---",
        "",
    ])
    
    # Strategy Summary
    lines.extend([
        "## 📋 策略说明",
        "",
        "### 集成策略",
        "",
        "1. **HeatMap分析** (Lotto-Craft): 2D频率定位 (近期vs远期)",
        "2. **Temperature评分**: 基于历史聚类的号码热度",
        "3. **Play/Skip信号** (Lotterycodex V2): 互补概率决策",
        "4. **NODS监测**: 遗漏期数追踪",
        "5. **票面评分** (5维度): 温度/模式/和值/遗漏/奇偶",
        "6. **组合模板** (Combinatorial Templates): Prevalent/Occasional/Rare分类",
        "7. **知乎策略优化** (NEW): 冷热比例/奇偶平衡/尾数分散/区间覆盖",
        "",
    ])
    
    # NEW: Zhihu Strategy Optimization Section
    lines.extend([
        "### 📊 知乎策略优化 (Zhihu Strategy Insights)",
        "",
        "> 基于知乎文章《普通人也能学会的彩票中奖技巧》的核心方法",
        "",
        "**核心策略要点:**",
        "",
        "| 策略 | 描述 | 目标比例 |",
        "|------|------|----------|",
        "| 冷热号码分析 | 20+期未出现为冷号 | 冷:热 = 3:2 |",
        "| 奇偶平衡 | 避免全奇/全偶 | 3:2 或 2:3 |",
        "| 尾数分散 | 选择不同尾数 | 覆盖7+个尾数 |",
        "| 区间覆盖 | 四区均匀分布 | 每区至少1个 |",
        "",
    ])
    
    # Get Zhihu betting advice
    try:
        betting_advice = jackpot_analyzer.get_zhihu_betting_advice(consecutive_losses=0)
        if betting_advice.get('suggestions'):
            lines.extend([
                "**💡 理性投注建议:**",
                "",
            ])
            for suggestion in betting_advice['suggestions'][:4]:
                lines.append(f"- {suggestion}")
            lines.append("")
    except Exception:
        pass
    
    lines.extend([
        "### 使用建议",
        "",
        "| 方案 | 适用场景 | 建议周期 | 理论赔率 |",
        "|------|----------|----------|----------|",
        "| 十中十 | 追求高命中率 | 3-5天 | 较低 |",
        "| 九中九 | 平衡型投注 | 5-7天 | 中等 |",
        "| 八中八 | 覆盖型投注 | 7-10天 | 中高 |",
        "| 七中七 | 核心号码追踪 | 7-10天 | 高 |",
        "| 六中六 | 进阶玩法 | 10-15天 | 较高 |",
        "| 五中五 | 高风险高回报 | 15-20天 | 最高 |",
        "",
        "---",
        "",
        "> ⚠️ **免责声明**: 彩票具有随机性，本分析仅供参考，请理性投注。",
    ])
    
    report_content = "\n".join(lines)
    
    # Save report
    output_dir = f"{config.OUTPUT_DIR}/kl8/{today_str}"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = f"{output_dir}/tiered_jackpot_optimization_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"\n✅ Report saved to: {report_path}")
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"💎 10 in 10: {selection_10}")
    print(f"🥇 9 in 9:  {selection_9}")
    print(f"🥈 8 in 8:  {selection_8}")
    print(f"🥉 7 in 7:  {selection_7}")
    print(f"🎯 6 in 6:  {selection_6}")
    print(f"⭐ 5 in 5:  {selection_5}")
    
    if validation_results:
        print(f"\n📊 Yesterday's Hit Rates:")
        for tier, result in validation_results.items():
            print(f"   {tier}: {result['hit_count']}/{result['total']} ({result['hit_rate']:.1f}%)")
    
    return report_path


if __name__ == "__main__":
    generate_enhanced_report()
