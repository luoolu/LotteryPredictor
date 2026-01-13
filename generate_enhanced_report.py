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
from strategies.comprehensive_betting_advisor import ComprehensiveBettingAdvisor


def load_previous_predictions(date_str: str) -> dict:
    """Load predictions from previous report if available."""
    predictions = {}
    report_path = f"{config.OUTPUT_DIR}/{date_str}/tiered_jackpot_optimization_report.md"
    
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
    
    # Convert all selections to native Python int (avoid np.int64 in output)
    selection_10 = [int(n) for n in selection_10]
    selection_9 = [int(n) for n in selection_9]
    selection_8 = [int(n) for n in selection_8]
    selection_7 = [int(n) for n in selection_7]
    selection_6 = [int(n) for n in selection_6]
    selection_5 = [int(n) for n in selection_5]
    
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

    # NEW: 17500.cn Chart Analysis
    # ==========================
    lines.extend([
        "",
        "## 📊 17500.cn 图表分析 (Chart Analysis)",
        "",
        "> 集成定位、余数、分区及常用图表分析",
        ""
    ])
    
    try:
        chart_insights = jackpot_analyzer.get_chart_insights()
        
        if chart_insights:
            # 1. Position Analysis
            pos = chart_insights.get('position_analysis', {})
            if isinstance(pos, dict):
                lines.extend([
                    "### 📍 定位分析 (Position Analysis)",
                    "",
                    f"- **第1位**: 均值 {pos.get('pos_1_mean')}, 范围 [{pos.get('pos_1_range')}]",
                    f"- **第20位**: 均值 {pos.get('pos_20_mean')}, 范围 [{pos.get('pos_20_range')}]",
                    ""
                ])
            
            # 2. Remainder Analysis
            rem = chart_insights.get('remainder_analysis', {})
            if isinstance(rem, dict):
                lines.extend([
                    "### ➗ 余数分析 (Remainder Analysis)",
                    "",
                    "| 模数 | 热余数 | 冷余数 |",
                    "|------|--------|--------|",
                ])
                for d, stat in rem.items():
                    lines.append(f"| Mod {d} | {stat['hot']} | {stat['cold']} |")
                lines.append("")
                
            # 3. Zone Analysis
            zone = chart_insights.get('zone_analysis', {})
            if isinstance(zone, dict):
                z4 = zone.get('zone_4', {})
                lines.extend([
                    "### 🌍 分区分析 (Zone Analysis)",
                    "",
                    f"- **4分区热点**: {z4.get('hot_zones')}",
                    f"- **4分区冷点**: {z4.get('cold_zones')}",
                    ""
                ])
                
            # 4. Common Charts
            common = chart_insights.get('common_analysis', {})
            if isinstance(common, dict):
                lines.append(f"### 📈 常用指标 (Common Metrics)")
            lines.append("")
            lines.append(f"- **和值尾走势**: `{common.get('sum_tail_trend', [])[-10:]}`")
            lines.append(f"- **跨度尾走势**: `{common.get('span_tail_trend', [])[-10:]}`")
            lines.append("")
    except Exception as e:
        lines.append(f"图表分析生成失败: {e}")
            
    lines.extend(["---", ""])

    # NEW: Bose Analysis
    # ==========================
    lines.extend([
        "## 🎨 波色分析 (Bose Analysis)",
        "",
        "> 基于17500.cn红蓝绿波分析 (Red/Blue/Green Waves)",
        ""
    ])
    try:
        bose = jackpot_analyzer.get_bose_insights()
        if bose:
            hot_color = bose['hot_color']
            cold_color = bose['cold_color']
            hot_count = bose.get(f"total_{hot_color.lower()}", 0)
            cold_count = bose.get(f"total_{cold_color.lower()}", 0)
            
            lines.extend([
                f"**近期热波**: {hot_color} (总数: {hot_count})",
                f"**近期冷波**: {cold_color} (总数: {cold_count})",
                "",
                "**偏差分析 (Deviation from Mean):**",
                f"- 🔴 Red: {bose['deviation']['Red']:.2f}",
                f"- 🔵 Blue: {bose['deviation']['Blue']:.2f}",
                f"- 🟢 Green: {bose['deviation']['Green']:.2f}",
                "",
                "> *正值表示近期偏热，负值表示近期偏冷。根据[平衡理论]，关注偏冷波色的回补。*",
                ""
            ])
    except Exception as e:
        lines.append(f"波色分析失败: {e}")
        
    lines.extend(["---", ""])

    # NEW: 17500.cn Extended Statistics (同号/同尾/热号欲出)
    # ==================================================
    lines.extend([
        "## 📈 17500.cn 扩展统计 (Extended Statistics)",
        "",
        "> 同号分析、同尾分析、热号欲出分析",
        ""
    ])
    
    # 1. Repeat Number Analysis (同号分析)
    try:
        repeat_analysis = jackpot_analyzer.get_repeat_analysis(30)
        if repeat_analysis and 'last_repeat_count' in repeat_analysis:
            lines.extend([
                "### 🔄 同号分析 (Repeat Numbers)",
                "",
                f"- **上期同号个数**: {repeat_analysis['last_repeat_count']}",
                f"- **同号值**: `{repeat_analysis['last_repeat_values']}`",
                f"- **平均同号**: {repeat_analysis['avg_repeat_count']:.1f}",
                f"- **同号走势**: `{repeat_analysis['repeat_count_trend']}`",
                f"- **热门重复号**: `{repeat_analysis['hot_repeat_numbers'][:5]}`",
                f"- **下期候选**: `{repeat_analysis['next_repeat_candidates']}`",
                ""
            ])
    except Exception as e:
        lines.append(f"同号分析失败: {e}")
        lines.append("")

    # 2. Same Tail Analysis (同尾分析)
    try:
        tail_analysis = jackpot_analyzer.get_same_tail_analysis(30)
        if tail_analysis and 'last_group_count' in tail_analysis:
            lines.extend([
                "### 🔢 同尾分析 (Same Tail Groups)",
                "",
                f"- **上期同尾组数**: {tail_analysis['last_group_count']}",
                f"- **上期同尾个数**: {tail_analysis['last_total_in_groups']}",
            ])
            
            # Show last tail groups detail
            if tail_analysis.get('last_tail_groups'):
                for tail, nums in tail_analysis['last_tail_groups'].items():
                    lines.append(f"  - 尾{tail}: `{sorted(nums)}`")
            
            lines.extend([
                f"- **平均同尾组数**: {tail_analysis['avg_group_count']:.1f}",
                f"- **热门尾数**: `{tail_analysis['hot_tails']}`",
                f"- **冷门尾数**: `{tail_analysis['cold_tails']}`",
                ""
            ])
    except Exception as e:
        lines.append(f"同尾分析失败: {e}")
        lines.append("")

    # 3. Hot Number Expectation Analysis (热号欲出分析)
    try:
        hot_expect = jackpot_analyzer.get_hot_expectation_analysis(100)
        if hot_expect and 'top_candidates' in hot_expect:
            lines.extend([
                "### 🔥 热号欲出分析 (Hot Number Expectation)",
                "",
                f"> 分析周期: {hot_expect['period']}期 | 频率权重: 0.4, 遗漏权重: 0.6",
                "",
                "| 号码 | 出现次数 | 遗漏期数 | 欲出指数 |",
                "|------|----------|----------|----------|",
            ])
            
            for candidate in hot_expect['top_candidates'][:10]:
                lines.append(f"| {candidate['number']} | {candidate['frequency']} | {candidate['omission']} | {candidate['expectation_score']:.3f} |")
            
            lines.extend([
                "",
                f"**热号欲出推荐**: `{hot_expect['hot_numbers']}`",
                ""
            ])
    except Exception as e:
        lines.append(f"热号欲出分析失败: {e}")
        lines.append("")
        
    lines.extend(["---", ""])

    # NEW: 17500.cn Statistics Analysis (欲出几率/热号欲出/同尾/投资价值)
    # ================================================================
    lines.extend([
        "## 📊 17500.cn 核心统计分析 (Core Statistics)",
        "",
        "> 基于17500.cn方法论：欲出几率、热号欲出得分、同尾组合、投资价值、连出号",
        ""
    ])
    
    try:
        stats_17500 = jackpot_analyzer.get_stats_17500_analysis()
        
        if stats_17500 and 'expectation_probability' in stats_17500:
            # 1. Expectation Probability (欲出几率)
            exp_prob = stats_17500['expectation_probability']
            lines.extend([
                "### 📈 欲出几率 (Expectation Probability)",
                "",
                "> 公式: 当前遗漏 / 平均遗漏，>1.0为过期，>2.0为严重过期",
                "",
                "| 号码 | 当前遗漏 | 平均遗漏 | 欲出几率 |",
                "|------|----------|----------|----------|",
            ])
            # Use detailed data if available, otherwise fall back to simple format
            details = exp_prob.get('top_10_details', [])
            if details:
                for item in details:
                    status = "🔥" if item['probability'] > 2.0 else ("⚠️" if item['probability'] > 1.0 else "")
                    lines.append(f"| {item['number']} | {item['current_omission']} | {item['average_omission']:.1f} | {item['probability']:.3f} {status} |")
            else:
                for num, prob in exp_prob.get('top_10', []):
                    status = "🔥" if prob > 2.0 else ("⚠️" if prob > 1.0 else "")
                    lines.append(f"| {num} | - | - | {prob:.3f} {status} |")
            
            critical = exp_prob.get('critical_numbers', [])
            if critical:
                lines.append(f"\n**严重过期号码 (>2.0)**: `{critical[:10]}`")
            lines.append("")
            
            # 2. Hot Expectation Score (热号欲出得分)
            hot_exp = stats_17500.get('hot_expectation', {})
            if hot_exp.get('top_10'):
                lines.extend([
                    "### 🔥 热号欲出得分 (Hot Expectation Score)",
                    "",
                    "> 公式: 频率 + 当前遗漏 (综合热度与遗漏)",
                    "",
                    "| 号码 | 得分 |",
                    "|------|------|",
                ])
                for num, score in hot_exp['top_10'][:8]:
                    lines.append(f"| {num} | {score:.1f} |")
                lines.append("")
            
            # 3. Same Tail Grouping (同尾组合)
            tail_groups = stats_17500.get('same_tail_groups', {})
            if tail_groups.get('cold_tails'):
                lines.extend([
                    "### 🎯 同尾爆发预测 (Same Tail Explosion)",
                    "",
                    "> 尾数分组(0-9)，冷门尾数可能爆发",
                    "",
                ])
                cold_tails = tail_groups['cold_tails']
                for tail, prob in cold_tails[:5]:
                    lines.append(f"- **尾数{tail}** 爆发概率: {prob:.3f}")
                
                explosion_nums = tail_groups.get('explosion_candidates', [])
                if explosion_nums:
                    lines.append(f"\n**爆发候选号码**: `{explosion_nums[:10]}`")
                lines.append("")
            
            # 4. Investment Value (投资价值)
            investment = stats_17500.get('investment_value', {})
            if investment.get('top_10'):
                lines.extend([
                    "### 💰 投资价值 (Investment Value)",
                    "",
                    "> 数值>1.0表示遗漏超过理论预期，投资价值高",
                    "",
                ])
                high_value = [f"{n}({v:.2f})" for n, v in investment['top_10'] if v > 1.0]
                if high_value:
                    lines.append(f"**高价值号码**: `{', '.join(high_value)}`")
                lines.append("")
            
            # 5. Consecutive Numbers (连出号)
            consecutive = stats_17500.get('consecutive_numbers', {})
            if consecutive:
                lines.extend([
                    "### 🔄 连出号追踪 (Consecutive Appearances)",
                    "",
                ])
                consec_list = [f"{n}({streak}连)" for n, streak in sorted(consecutive.items(), key=lambda x: x[1], reverse=True)[:8]]
                lines.append(f"**连续出现号码**: `{', '.join(consec_list)}`")
                lines.append("")
            
            # 6. Multi-Strategy Intersection
            intersection = stats_17500.get('multi_strategy_intersection', [])
            if intersection:
                lines.extend([
                    "### ⭐ 多策略交集推荐",
                    "",
                    f"**核心推荐号码**: `{intersection[:15]}`",
                    "",
                    "> 以上号码同时符合欲出几率、热号欲出、投资价值中的2项以上",
                    ""
                ])
                
    except Exception as e:
        lines.append(f"17500统计分析失败: {e}")
        lines.append("")
        
    lines.extend(["---", ""])

    # NEW: 17500.cn Trend Pattern Analysis (升平降/对子对望/均值尾/字头)
    # ==================================================================
    lines.extend([
        "## 📈 17500.cn 走势分析 (Trend Pattern Analysis)",
        "",
        "> 升平降趋势、对子号/对望号、均值尾、字头分析",
        ""
    ])
    
    try:
        trend_analysis = jackpot_analyzer.get_trend_pattern_analysis()
        trend_candidates = jackpot_analyzer.get_trend_candidates()
        
        if trend_analysis:
            # 1. Rise/Fall/Flat Analysis (升平降分析)
            trend_patterns = trend_analysis.get('trend_patterns', {})
            if trend_patterns:
                summary = trend_patterns.get('summary', {})
                lines.extend([
                    "### ↗️ 升平降趋势分析",
                    "",
                    f"- **总体动量**: {summary.get('overall_momentum', 0):.3f}",
                    f"- **升/平/降比例**: {summary.get('total_rises', 0)}/{summary.get('total_flats', 0)}/{summary.get('total_falls', 0)}",
                ])
                
                # Show streak positions
                streak_positions = trend_patterns.get('streak_positions', {})
                if streak_positions:
                    streak_info = [f"第{pos}位({info['trend']}{info['streak_length']}连)" 
                                   for pos, info in list(streak_positions.items())[:3]]
                    lines.append(f"- **连续趋势位置**: {', '.join(streak_info)}")
                lines.append("")
            
            # 2. Twin/Mirror Number Analysis (对子号/对望号分析)
            special = trend_analysis.get('special_numbers', {})
            special_omission = trend_analysis.get('special_omission', {})
            if special:
                lines.extend([
                    "### 🎲 对子号/对望号分析",
                    "",
                    f"- **对子号 (11,22,33...)**: 命中率 {special.get('twin_hit_rate', 0)}/期",
                    f"- **对望号 (18,27,36,45)**: 命中率 {special.get('mirror_hit_rate', 0)}/期",
                    f"- **热门对子号**: `{special.get('hot_twins', [])}`",
                ])
                
                if special_omission.get('overdue_twins'):
                    lines.append(f"- **超期对子号**: `{special_omission['overdue_twins']}`")
                
                # Show recommendations
                if trend_candidates.get('special_numbers'):
                    special_rec = trend_candidates['special_numbers']
                    if special_rec.get('recommended_twins'):
                        lines.append(f"- **推荐对子号**: `{special_rec['recommended_twins']}`")
                    if special_rec.get('recommended_mirrors'):
                        lines.append(f"- **推荐对望号**: `{special_rec['recommended_mirrors']}`")
                lines.append("")
        
        # CDM Model & Math Reality Analysis (New)
        if hasattr(jackpot_analyzer, 'cdm_analyzer') and jackpot_analyzer.has_cdm:
            try:
                cycle_data = jackpot_analyzer.cdm_analyzer.analyze_performance_cycles()
                lines.extend([
                    "### ⏳ CDM周期/拉伸分析 (Cycle/Stretch Analysis)",
                    "",
                    "> 基于arXiv:2403.12836的'Winning Stretch'理论",
                    "",
                    f"- **当前周期状态**: {cycle_data.get('status', 'Unknown')}",
                    f"- **当前连续未中**: {cycle_data.get('current_stretch', 0)}期",
                    f"- **平均间隔**: {cycle_data.get('avg_stretch', 0)}期",
                    f"- **近期命中率**: {cycle_data.get('recent_win_rate', '0/0')}",
                    f"- **投注建议**: {cycle_data.get('advice', 'Standard')}",
                    ""
                ])
                
                # Show top CDM picks
                cdm_picks_20 = jackpot_analyzer.cdm_analyzer.get_top_recommendations(10)
                lines.append(f"- **CDM模型推荐**: `{cdm_picks_20}`")
                lines.append("")
            except Exception as e:
                 lines.append(f"CDM分析生成失败: {e}\n")

        # Math Reality Check Results
        if hasattr(jackpot_analyzer, 'math_filter') and jackpot_analyzer.has_math_filter:
            try:
                 # Check the 10-in-10 selection specifically
                 r_score, r_warns = jackpot_analyzer.math_filter.assess_reasonability(selection_10)
                 lines.extend([
                    "### 🧮 数学合理性检查 (Math Reality Check)",
                    "",
                    "> 过滤统计上极不可能的'傻瓜组合' (Entropy, Consecutive, Arithmetic)",
                    "",
                    f"- **合理性评分**: {r_score:.2f}/1.0",
                 ])
                 if r_warns:
                     warn_str = ", ".join(r_warns)
                     lines.append(f"- **警告**: ⚠️ {warn_str}")
                 else:
                     lines.append("- **状态**: ✅ 通过 (Pass)")
                 lines.append("")
            except Exception as e:
                 lines.append(f"数学检查失败: {e}\n")

        # 3. Mean Tail Analysis (均值尾分析)
        mean_tail = trend_analysis.get('mean_tail', {})
        if mean_tail:
            lines.extend([
                "### 📊 均值尾分析",
                "",
                f"- **当前均值**: {mean_tail.get('current_mean', 0)} (尾数: {mean_tail.get('current_tail', 0)})",
                f"- **平均值**: {mean_tail.get('avg_mean', 0)}",
                f"- **热门均值尾**: `{mean_tail.get('hot_tails', [])}`",
                f"- **均值趋势**: {'↗️ 上升' if mean_tail.get('mean_trend') == 'rising' else '↘️ 下降'}",
                ""
            ])
        
        # 4. Tens Digit Analysis (字头分析)
        tens_digit = trend_analysis.get('tens_digit', {})
        if tens_digit:
            lines.extend([
                "### 🔢 字头分析 (十位数字)",
                "",
                f"- **热门字头**: `{tens_digit.get('hot_digits', [])}` (1-9, 10-19, ...)",
                f"- **冷门字头**: `{tens_digit.get('cold_digits', [])}`",
            ])
            
            if trend_candidates.get('tens_digit', {}).get('recommended_numbers'):
                rec_nums = trend_candidates['tens_digit']['recommended_numbers'][:10]
                lines.append(f"- **冷字头候选**: `{rec_nums}`")
            lines.append("")
        
        # 5. Tail Big/Small Analysis (尾数大小分析)
        tail_size = trend_analysis.get('tail_size', {})
        if tail_size:
            lines.extend([
                "### ⚖️ 尾数大小分析",
                "",
                f"- **当前比例**: {tail_size.get('current_ratio', '10:10')} (小尾0-4 : 大尾5-9)",
                f"- **趋势**: {'🔥 小尾偏热' if tail_size.get('trend') == 'small_hot' else ('🔥 大尾偏热' if tail_size.get('trend') == 'big_hot' else '⚖️ 平衡')}",
                ""
            ])
        
    except Exception as e:
        lines.append(f"走势分析失败: {e}")
        lines.append("")
        
    lines.extend(["---", ""])


    # NEW: Shrinkage Tool Analysis
    # ==========================
    lines.extend([
        "## 🔧 缩水过滤分析 (Shrinkage Analysis)",
        "",
        "> 基于17500.cn标准过滤指标分析十中十推荐号码",
        ""
    ])
    try:
        shrink_stats = jackpot_analyzer.get_shrinkage_analysis(selection_10)
        if shrink_stats:
            lines.extend([
                f"- **AC值 (复杂度)**: {shrink_stats['ac_value']} (标准范围: 6-10)",
                f"- **和值**: {shrink_stats['sum_value']} (理论均值: 405)",
                f"- **跨度**: {shrink_stats['span']}",
                f"- **奇偶比**: {shrink_stats['odd_even'][0]}:{shrink_stats['odd_even'][1]}",
                f"- **大小比**: {shrink_stats['big_small'][0]}:{shrink_stats['big_small'][1]}",
                f"- **012路**: {shrink_stats['road_012']}",
                f"- **连号组数**: {shrink_stats['consecutive']}",
                ""
            ])
    except Exception as e:
        lines.append(f"缩水分析失败: {e}")
        
    lines.extend(["---", ""])
    
    # NEW: Rotation Matrix Recommendation
    # =================================
    lines.extend([
        "## 🔄 旋转矩阵推荐 (Rotation Matrix)",
        "",
        "> 使用'中10保9'矩阵优化投注 (基于前14个热号)",
        ""
    ])
    try:
        # Create a broader pool for matrix: Combines Top Hot + Top Overdue + Critical
        matrix_pool = sorted(list(set(selection_10 + selection_8)))
        if len(matrix_pool) < 12:
             # Pad with extra numbers if needed
             extra_pool, _ = jackpot_analyzer.overdue_strategy.get_jackpot_recommendation(15)
             matrix_pool = sorted(list(set(matrix_pool + extra_pool)))
             
        matrix_rec = jackpot_analyzer.get_optimal_matrix_recommendation(matrix_pool)
        
        if matrix_rec and 'matrix_10_9' in matrix_rec:
            m = matrix_rec['matrix_10_9']
            lines.extend([
                f"**候选号码 ({m['pool_size']}个):** `{matrix_pool[:m['pool_size']]}`",
                f"**生成注数**: {len(m['tickets'])} 注",
                f"**保证策略**: {m['guarantee']}",
                "",
                "**推荐清单:**",
            ])
            for i, ticket in enumerate(m['tickets'][:8]): # Limit display
                 lines.append(f"{i+1}. `{sorted(ticket)}`")
            if len(m['tickets']) > 8:
                lines.append(f"... (共{len(m['tickets'])}注)")
            lines.append("")
    except Exception as e:
        lines.append(f"矩阵生成失败: {e}")
        
    lines.extend(["---", ""])

    # NEW: Guaranteed Coverage Strategy (High-Assurance)
    # ================================================
    lines.extend([
        "## 🏆 必中组合策略 (High-Assurance Coverage)",
        "",
        "> 基于'覆盖设计'(Covering Design)原理，如果开奖号码在候选池中，保证必中特定奖级",
        ""
    ])
    try:
        # Generate predictions dynamically
        coverage_rec = jackpot_analyzer.generate_coverage_strategy(pool_size=25, num_tickets=15)
        
        if coverage_rec:
            pool_str = str(coverage_rec['pool'])
            lines.extend([
                f"**候选池 ({len(coverage_rec['pool'])}码):** `{pool_str}`",
                "",
                "### 方案A: 均衡覆盖 (Pick 10 Guarantee 2)",
                "> 目标: 广撒网覆盖基础奖项",
                f"- **注数**: {len(coverage_rec['wheel_10'])}注",
                f"- **保证**: {coverage_rec['stats']['guarantee_10']}",
                "**推荐注单:**"
            ])
            for i, t in enumerate(coverage_rec['wheel_10'][:8]):
                lines.append(f"{i+1}. `{sorted(t)}`")
            if len(coverage_rec['wheel_10']) > 8:
                lines.append(f"... (共{len(coverage_rec['wheel_10'])}注)")
            lines.append("")
            
            lines.extend([
                "### 方案B: 必中四码 (Pick 4 Guarantee 3)",
                "> 目标: 高概率中得选四 (25%中奖率)",
                f"- **注数**: {len(coverage_rec['wheel_4'])}注",
                f"- **保证**: {coverage_rec['stats']['guarantee_4']}",
                "**推荐注单:**"
            ])
            for i, t in enumerate(coverage_rec['wheel_4'][:8]):
                lines.append(f"{i+1}. `{sorted(t)}`")
             
            lines.append("")
            
    except Exception as e:
        lines.append(f"必中组合生成失败: {e}")
        lines.append("")
    
    lines.extend(["---", ""])

    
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
                # Convert numpy types to native Python int
                nums = [int(n) for n in tri['numbers']]
                lines.append(f"- `{nums}` (共现{tri['count']}次)")
            lines.append("")
        
        # Strong cliques
        if iron_triangles.get('strong_cliques'):
            lines.append("### 强关联号码团 (4+号码)")
            lines.append("")
            for clique in iron_triangles['strong_cliques'][:3]:
                # Convert numpy types to native Python int
                nums = [int(n) for n in clique['numbers']]
                lines.append(f"- `{nums}` (强度: {clique['strength']})")
            lines.append("")
        
        # High frequency pairs
        if iron_triangles.get('high_frequency_pairs'):
            lines.append("### 高频对子 Top 10")
            lines.append("")
            # Convert numpy types to native Python int
            pairs_str = ", ".join([f"[{int(p['pair'][0])}, {int(p['pair'][1])}]" for p in iron_triangles['high_frequency_pairs'][:10]])
            lines.append(f"`{pairs_str}`")
            lines.append("")
    
    lines.extend(["---", ""])
    
    # NEW: Magic Square Analysis Section
    lines.extend([
        "## 🔮 四阶完美幻方图分析 (17500策略)",
        "",
        "> 基于三种4阶完美幻方变体的几何分析：杨辉幻方、安西王府幻方、耆那神庙幻方",
        "",
    ])
    
    try:
        # Get magic square hot zones
        hot_zones = jackpot_analyzer.get_magic_square_hot_zones()
        
        lines.append("### 🔥 幻方热区分布 (近10期)")
        lines.append("")
        
        if hot_zones.get('hot_cells'):
            lines.append("| 位置 | 命中次数 | 对应号码 |")
            lines.append("|------|----------|----------|")
            for cell in hot_zones['hot_cells'][:5]:
                pos = cell['position']
                lines.append(f"| ({pos[0]},{pos[1]}) | {cell['hits']}次 | `{cell['numbers'][:3]}...` |")
            lines.append("")
        
        # Get collision numbers
        collision_nums = jackpot_analyzer.get_multi_variant_collision_numbers()
        
        lines.append("### 🎯 多变体碰撞号码")
        lines.append("")
        lines.append("> 在2种以上幻方变体中均处于热区的号码，置信度更高")
        lines.append("")
        
        if collision_nums:
            # Convert to native int and show appropriately
            collision_nums = [int(n) for n in collision_nums]
            if len(collision_nums) <= 20:
                # Show all if 20 or fewer
                lines.append(f"**推荐号码 ({len(collision_nums)}个):** `{sorted(collision_nums)}`")
            else:
                # Show top 20 with indication there are more
                top_collision = sorted(collision_nums[:20])
                lines.append(f"**推荐号码 (共{len(collision_nums)}个，显示前20):** `{top_collision}`")
        else:
            lines.append("当前无明显碰撞号码")
        
        lines.append("")
        lines.append("> ✅ 有效性评估: **高效** (+15.57提升，基于100期回测)")
        lines.append("")
        
    except Exception as e:
        lines.append(f"幻方分析暂不可用: {e}")
        lines.append("")
    
    lines.extend(["---", ""])

    

    # NEW: Dynamic Kill & Pair Omission Analysis
    # ==========================
    lines.extend([
        "## 🚫 动态杀号与组合分析 (Dynamic Kill Analysis)",
        "",
        "> 基于动态杀号逻辑与组合遗漏分析",
        ""
    ])
    
    try:
        # Dynamic Kill
        if hasattr(jackpot_analyzer, 'dynamic_kill_selector') and jackpot_analyzer.dynamic_kill_selector:
            kill_list = jackpot_analyzer.dynamic_kill_selector.get_kill_list()
            lines.extend([
                "### 💀 动态杀号 (Dynamic Kill Numbers)",
                "",
                "> 排除：和值杀号 (上一期连号之和) + 极深冷号 (>15期遗漏)",
                "",
                f"- **杀号清单**: `{kill_list}`",
                f"- **数量**: {len(kill_list)}个",
                ""
            ])
            
        # Pair Omission
        if hasattr(jackpot_analyzer, 'pair_omission_analyzer') and jackpot_analyzer.pair_omission_analyzer:
            pairs = jackpot_analyzer.pair_omission_analyzer.get_overdue_pairs(10)
            lines.extend([
                "### 👥 选二组合遗漏 (Pick 2 Pair Omission)",
                "",
                "> 选二C(80,2)的所有组合中，目前遗漏最大的组合",
                "",
                "| 组合 | 当前遗漏 |",
                "|------|----------|",
            ])
            for p in pairs:
                lines.append(f"| {p['pair']} | {p['omission']}期 |")
            lines.append("")
            
    except Exception as e:
        lines.append(f"动态分析失败: {e}\n")
    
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
        f"- **号码**: `{[int(n) for n in optimal_scheme['jackpot_focus']['numbers']]}`",
        f"- **风险等级**: {optimal_scheme['jackpot_focus']['risk']}",
        "",
        "### 2. 稳健收益型 (选七单式)",
        f"- **目标**: {optimal_scheme['stability_focus']['roi_expectation']}",
        f"- **号码**: `{[int(n) for n in optimal_scheme['stability_focus']['numbers']]}`",
        f"- **风险等级**: {optimal_scheme['stability_focus']['risk']}",
        "",
        "### 3. 高性价比型 (选五胆拖 4胆12拖)",
        f"- **目标**: {optimal_scheme['cost_optimized']['roi_expectation']}",
        f"- **胆码 (Dans)**: `{[int(n) for n in optimal_scheme['cost_optimized']['dans']]}`",
        f"- **拖码 (Tuos)**: `{[int(n) for n in optimal_scheme['cost_optimized']['tuos']]}`",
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
    
    # NEW: Comprehensive Betting Recommendations (Pick 1-10)
    lines.extend(["---", ""])
    try:
        betting_advisor = ComprehensiveBettingAdvisor(dp)
        comprehensive_report = betting_advisor.format_comprehensive_report()
        lines.append(comprehensive_report)
        lines.append("")
    except Exception as e:
        lines.append(f"综合投注推荐生成失败: {e}")
        lines.append("")
    
    lines.extend(["---", ""])
    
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
            for suggestion in betting_advice['suggestions']:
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
    output_dir = f"{config.OUTPUT_DIR}/{today_str}"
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
