#!/usr/bin/env python3
"""
Magic Square Effectiveness Test

Evaluates the effectiveness of the 4th-order perfect magic square method 
from 17500.cn for KL8 lottery prediction.

Tests three variants:
1. Yang Hui Magic Square (杨辉幻方)
2. Anxi Wangfu Magic Square (安西王府幻方)
3. Jaina Temple Magic Square (耆那神庙幻方)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from collections import Counter, defaultdict
from data_processor import DataProcessor
from strategies.jackpot_strategy import JackpotAnalyzer
import config


def run_magic_square_backtest(test_periods: int = 50) -> dict:
    """
    Run backtest to evaluate magic square prediction effectiveness.
    
    Args:
        test_periods: Number of periods to test
        
    Returns:
        Dict with effectiveness metrics for each variant and collision analysis
    """
    print("=" * 60)
    print("四阶完美幻方图 有效性分析")
    print("=" * 60)
    
    # Load data
    data_processor = DataProcessor()
    data_processor.load_data()
    df = data_processor.df
    all_numbers = df[config.NUMBER_COLUMNS].values
    n_draws = len(all_numbers)
    
    if n_draws < test_periods + 30:
        test_periods = n_draws - 30
    
    print(f"\n测试期数: {test_periods}")
    print(f"总数据期数: {n_draws}")
    
    # Magic square variant definitions (base 1-16)
    magic_variants = {
        'yang_hui': [
            [16,  3,  2, 13],
            [ 5, 10, 11,  8],
            [ 9,  6,  7, 12],
            [ 4, 15, 14,  1]
        ],
        'anxi_wangfu': [
            [ 1, 15, 14,  4],
            [ 9,  6,  7, 12],
            [ 5, 10, 11,  8],
            [13,  3,  2, 16]
        ],
        'jaina_temple': [
            [ 7, 12,  1, 14],
            [ 2, 13,  8, 11],
            [16,  3, 10,  5],
            [ 9,  6, 15,  4]
        ]
    }
    
    # Build full magic squares for 1-80
    def build_full_squares(base_square):
        squares = {}
        positions = {}
        for group in range(5):
            offset = group * 16
            square = []
            for row in range(4):
                square_row = []
                for col in range(4):
                    num = base_square[row][col] + offset
                    square_row.append(num)
                    positions[num] = (group, row, col)
                square.append(square_row)
            squares[group] = square
        return squares, positions
    
    all_squares = {}
    all_positions = {}
    for name, base in magic_variants.items():
        all_squares[name], all_positions[name] = build_full_squares(base)
    
    results = {
        'variant_results': {},
        'collision_results': {},
        'summary': {}
    }
    
    # Backtest each variant
    for variant_name in magic_variants.keys():
        print(f"\n--- {variant_name.replace('_', ' ').title()} 幻方 ---")
        
        squares = all_squares[variant_name]
        positions = all_positions[variant_name]
        
        hot_zone_hits = []
        line_pattern_hits = []
        
        for i in range(test_periods):
            idx = n_draws - test_periods + i
            
            # Analyze recent 10 draws before this period
            recent_draws = all_numbers[idx-10:idx]
            actual_draw = set(all_numbers[idx])
            
            # Find hot zones (positions hit >=5 times in recent 10)
            position_map = [[0]*4 for _ in range(4)]
            for draw in recent_draws:
                for num in draw:
                    if num in positions:
                        _, row, col = positions[num]
                        position_map[row][col] += 1
            
            # Get hot zone numbers
            hot_zone_nums = set()
            for row in range(4):
                for col in range(4):
                    if position_map[row][col] >= 5:
                        for g in range(5):
                            hot_zone_nums.add(squares[g][row][col])
            
            # Count hits
            hot_hits = len(hot_zone_nums.intersection(actual_draw))
            hot_zone_hits.append(hot_hits)
            
            # Line pattern analysis (row/col/diag with 2+ hits)
            prev_draw = set(all_numbers[idx-1])
            line_candidates = set()
            
            for group in range(5):
                square = squares[group]
                
                # Check rows
                for row in range(4):
                    row_nums = [square[row][c] for c in range(4)]
                    if len(set(row_nums) & prev_draw) >= 2:
                        line_candidates.update(set(row_nums) - prev_draw)
                
                # Check cols
                for col in range(4):
                    col_nums = [square[r][col] for r in range(4)]
                    if len(set(col_nums) & prev_draw) >= 2:
                        line_candidates.update(set(col_nums) - prev_draw)
                
                # Check diagonals
                diag1 = [square[i][i] for i in range(4)]
                diag2 = [square[i][3-i] for i in range(4)]
                for diag in [diag1, diag2]:
                    if len(set(diag) & prev_draw) >= 2:
                        line_candidates.update(set(diag) - prev_draw)
            
            line_hits = len(line_candidates.intersection(actual_draw))
            line_pattern_hits.append(line_hits)
        
        # Calculate random baseline
        # Expected hot zone: ~20 numbers out of 80, hitting 20 winners
        expected_hot = 20 * 20 / 80  # ~5 random hits
        expected_line = 15 * 20 / 80  # ~3.75 random hits
        
        avg_hot = np.mean(hot_zone_hits)
        avg_line = np.mean(line_pattern_hits)
        
        results['variant_results'][variant_name] = {
            'hot_zone_avg_hits': avg_hot,
            'hot_zone_max': max(hot_zone_hits),
            'hot_zone_baseline': expected_hot,
            'hot_zone_improvement': avg_hot - expected_hot,
            'line_pattern_avg': avg_line,
            'line_pattern_baseline': expected_line,
            'line_pattern_improvement': avg_line - expected_line
        }
        
        print(f"  热区平均命中: {avg_hot:.2f} (基线: {expected_hot:.2f})")
        print(f"  热区提升: {avg_hot - expected_hot:+.2f}")
        print(f"  行列模式平均命中: {avg_line:.2f} (基线: {expected_line:.2f})")
    
    # Multi-variant collision analysis
    print(f"\n--- 多变体碰撞分析 ---")
    
    collision_hits = []
    for i in range(test_periods):
        idx = n_draws - test_periods + i
        actual_draw = set(all_numbers[idx])
        
        # Analyze recent 10 draws
        recent_draws = all_numbers[idx-10:idx]
        
        variant_hot = {}
        for variant_name in magic_variants.keys():
            positions = all_positions[variant_name]
            squares = all_squares[variant_name]
            
            position_map = [[0]*4 for _ in range(4)]
            for draw in recent_draws:
                for num in draw:
                    if num in positions:
                        _, row, col = positions[num]
                        position_map[row][col] += 1
            
            hot_nums = set()
            for row in range(4):
                for col in range(4):
                    if position_map[row][col] >= 5:
                        for g in range(5):
                            hot_nums.add(squares[g][row][col])
            
            variant_hot[variant_name] = hot_nums
        
        # Find collision numbers (hot in 2+ variants)
        collision_count = Counter()
        for nums in variant_hot.values():
            for n in nums:
                collision_count[n] += 1
        
        collision_nums = {n for n, c in collision_count.items() if c >= 2}
        hits = len(collision_nums.intersection(actual_draw))
        collision_hits.append(hits)
    
    avg_collision = np.mean(collision_hits)
    expected_collision = 10 * 20 / 80  # ~2.5 random
    
    results['collision_results'] = {
        'avg_hits': avg_collision,
        'max_hits': max(collision_hits),
        'baseline': expected_collision,
        'improvement': avg_collision - expected_collision
    }
    
    print(f"  碰撞号码平均命中: {avg_collision:.2f} (基线: {expected_collision:.2f})")
    print(f"  碰撞号码提升: {avg_collision - expected_collision:+.2f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("有效性评估总结")
    print("=" * 60)
    
    all_improvements = []
    for v, r in results['variant_results'].items():
        all_improvements.append(r['hot_zone_improvement'])
    all_improvements.append(results['collision_results']['improvement'])
    
    avg_improvement = np.mean(all_improvements)
    
    if avg_improvement > 1.0:
        effectiveness = "高效"
        recommendation = "建议集成使用"
    elif avg_improvement > 0.5:
        effectiveness = "中等"
        recommendation = "建议作为辅助因子"
    else:
        effectiveness = "有限"
        recommendation = "建议降低权重"
    
    results['summary'] = {
        'overall_effectiveness': effectiveness,
        'avg_improvement': avg_improvement,
        'recommendation': recommendation,
        'test_periods': test_periods
    }
    
    print(f"\n整体有效性评级: {effectiveness}")
    print(f"平均提升幅度: {avg_improvement:+.2f}")
    print(f"集成建议: {recommendation}")
    
    return results


def generate_current_predictions():
    """Generate current magic square predictions for reporting."""
    print("\n" + "=" * 60)
    print("当前幻方预测")
    print("=" * 60)
    
    data_processor = DataProcessor()
    data_processor.load_data()
    
    analyzer = JackpotAnalyzer(data_processor)
    
    # Get hot zones
    hot_zones = analyzer.get_magic_square_hot_zones()
    print(f"\n热区分布:")
    for cell in hot_zones.get('hot_cells', [])[:5]:
        pos = cell['position']
        print(f"  位置 ({pos[0]},{pos[1]}): {cell['hits']}次命中 -> 号码: {cell['numbers']}")
    
    # Get collision numbers
    collision = analyzer.get_multi_variant_collision_numbers()
    print(f"\n多变体碰撞号码 ({len(collision)}个):")
    print(f"  {sorted(collision[:20])}")
    
    return hot_zones, collision


if __name__ == "__main__":
    # Run effectiveness test
    results = run_magic_square_backtest(test_periods=100)
    
    # Generate current predictions
    hot_zones, collision = generate_current_predictions()
    
    print("\n" + "=" * 60)
    print("分析完成")
    print("=" * 60)
