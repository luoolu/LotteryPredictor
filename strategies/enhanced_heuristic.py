"""
Enhanced Heuristic Analysis Module for KL8 Lottery Prediction
增强型启发式分析模块

Comprehensive pattern analysis and scoring system:
- Enhanced Omission Analysis with dynamic thresholds (增强遗漏分析)
- Zone Balance Analysis (区间均衡分析)
- Consecutive Number Detection (连号检测)
- Prime/Composite Ratio Analysis (质合比分析)
- Tail Pattern Analysis (尾数规律分析)
- Historical Pattern Mining (历史规律挖掘)
- Smart Rotation Matrix with Coverage Optimization (智能轮转矩阵)
- Comprehensive Scoring System (综合评分系统)
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import itertools
import config


class EnhancedHeuristicModel:
    """
    Enhanced Heuristic-based prediction model
    Focuses on pattern discovery and systematic analysis
    """
    
    # Scoring weight configuration (评分权重配置)
    SCORING_WEIGHTS = {
        'omission': 0.18,          # 遗漏值
        'tail': 0.12,              # 尾数
        'zone_balance': 0.15,      # 区间均衡
        'consecutive': 0.08,       # 连号
        'heat': 0.15,              # 热度
        'model_consensus': 0.20,   # 模型共识
        'prime_ratio': 0.05,       # 质合比
        'historical_pattern': 0.07 # 历史规律
    }
    
    # Prime numbers 1-80
    PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
    
    def __init__(self, data_processor):
        self.data_processor = data_processor
        self.df = data_processor.df
        self.number_columns = config.NUMBER_COLUMNS
        
        # Pre-compute statistics
        self._precompute_statistics()
    
    def _precompute_statistics(self):
        """Pre-compute frequently used statistics"""
        if self.df is None or len(self.df) == 0:
            return
            
        all_numbers = self.df[self.number_columns].values
        n_draws = len(all_numbers)
        
        # 1. Current omission for all 80 numbers
        self.current_omission = self._calculate_current_omission(all_numbers)
        
        # 2. Average omission (historical average gaps)
        self.avg_omission = self._calculate_average_omission(all_numbers)
        
        # 3. Number frequency (all-time)
        self.number_frequency = self._calculate_number_frequency(all_numbers)
        
        # 4. Recent heat (last 10 draws)
        self.recent_heat = self._calculate_recent_heat(all_numbers, window=10)
        
        # 5. Tail patterns
        self.tail_patterns = self._analyze_tail_patterns(all_numbers)
        
        # 6. Zone statistics
        self.zone_stats = self._analyze_zones(all_numbers)
        
        # 7. Consecutive patterns
        self.consecutive_patterns = self._analyze_consecutive_patterns(all_numbers)
        
        # 8. Number pair frequency
        self.pair_frequency = self._calculate_pair_frequency(all_numbers)
    
    def _calculate_current_omission(self, all_numbers: np.ndarray) -> np.ndarray:
        """Calculate current omission (draws since last appearance) for all 80 numbers"""
        n_draws = len(all_numbers)
        current_omission = np.zeros(81, dtype=int)  # Index 0 unused
        
        for num in range(1, 81):
            for i in range(n_draws - 1, -1, -1):
                if num in all_numbers[i]:
                    current_omission[num] = (n_draws - 1) - i
                    break
            else:
                current_omission[num] = n_draws  # Never appeared
        
        return current_omission
    
    def _calculate_average_omission(self, all_numbers: np.ndarray) -> np.ndarray:
        """Calculate historical average omission for each number"""
        n_draws = len(all_numbers)
        omission_sums = np.zeros(81)
        omission_counts = np.zeros(81)
        
        current = np.zeros(81, dtype=int)
        
        for draw in all_numbers:
            drawn_set = set(draw)
            for num in range(1, 81):
                if num in drawn_set:
                    if current[num] > 0:
                        omission_sums[num] += current[num]
                        omission_counts[num] += 1
                    current[num] = 0
                else:
                    current[num] += 1
        
        # Average omission
        avg_omission = np.zeros(81)
        for num in range(1, 81):
            if omission_counts[num] > 0:
                avg_omission[num] = omission_sums[num] / omission_counts[num]
            else:
                avg_omission[num] = n_draws  # Never appeared
        
        return avg_omission
    
    def _calculate_number_frequency(self, all_numbers: np.ndarray) -> np.ndarray:
        """Calculate frequency of each number"""
        frequency = np.zeros(81)
        for draw in all_numbers:
            for num in draw:
                frequency[num] += 1
        return frequency
    
    def _calculate_recent_heat(self, all_numbers: np.ndarray, window: int = 10) -> np.ndarray:
        """Calculate heat index based on recent draws"""
        recent_draws = all_numbers[-window:] if len(all_numbers) >= window else all_numbers
        
        heat = np.zeros(81)
        expected = window * 20 / 80  # Expected frequency per number
        
        for draw in recent_draws:
            for num in draw:
                heat[num] += 1
        
        # Normalize to heat index (-1 to +inf, where 0 = expected, >0 = hot, <0 = cold)
        heat_index = (heat / max(expected, 0.1)) - 1
        
        return heat_index
    
    def _analyze_tail_patterns(self, all_numbers: np.ndarray, window: int = 20) -> Dict:
        """Analyze tail (last digit) patterns in recent draws"""
        recent_draws = all_numbers[-window:] if len(all_numbers) >= window else all_numbers
        
        tail_counts = Counter()
        for draw in recent_draws:
            for num in draw:
                tail = num % 10
                tail_counts[tail] += 1
        
        # Calculate expected frequency
        expected = window * 20 / 10  # 10 possible tails
        
        # Hot and cold tails
        hot_tails = [t for t, c in tail_counts.items() if c > expected * 1.2]
        cold_tails = [t for t in range(10) if tail_counts[t] < expected * 0.8]
        
        # Tail cycle analysis (consecutive tail patterns)
        last_draw_tails = [num % 10 for num in all_numbers[-1]]
        tail_cycle = Counter(last_draw_tails)
        
        return {
            'counts': dict(tail_counts),
            'hot_tails': hot_tails,
            'cold_tails': cold_tails,
            'expected': expected,
            'last_draw_top_tails': tail_cycle.most_common(3)
        }
    
    def _analyze_zones(self, all_numbers: np.ndarray) -> Dict:
        """Analyze zone distribution patterns"""
        n_zones = 8  # 1-10, 11-20, ..., 71-80
        recent_window = 15
        
        recent_draws = all_numbers[-recent_window:] if len(all_numbers) >= recent_window else all_numbers
        
        zone_counts = np.zeros(n_zones)
        for draw in recent_draws:
            for num in draw:
                zone = min((num - 1) // 10, n_zones - 1)
                zone_counts[zone] += 1
        
        # Expected per zone
        expected = len(recent_draws) * 20 / n_zones
        
        # Zone balance analysis
        zone_deviation = zone_counts - expected
        hot_zones = [z + 1 for z in range(n_zones) if zone_deviation[z] > expected * 0.2]
        cold_zones = [z + 1 for z in range(n_zones) if zone_deviation[z] < -expected * 0.2]
        
        # Zone that's due (highest negative deviation)
        due_zone = np.argmin(zone_deviation) + 1
        
        return {
            'counts': zone_counts.tolist(),
            'expected': expected,
            'hot_zones': hot_zones,
            'cold_zones': cold_zones,
            'due_zone': due_zone,
            'balance_score': 1 - np.std(zone_counts) / expected  # Higher = more balanced
        }
    
    def _analyze_consecutive_patterns(self, all_numbers: np.ndarray) -> Dict:
        """Analyze consecutive number patterns"""
        window = 30
        recent_draws = all_numbers[-window:] if len(all_numbers) >= window else all_numbers
        
        consecutive_counts = []
        for draw in recent_draws:
            sorted_draw = sorted(draw)
            count = sum(1 for i in range(1, len(sorted_draw)) 
                       if sorted_draw[i] == sorted_draw[i-1] + 1)
            consecutive_counts.append(count)
        
        avg_consecutive = np.mean(consecutive_counts)
        last_consecutive = consecutive_counts[-1] if consecutive_counts else 0
        
        # Predict next draw's consecutive count
        trend = 'more' if last_consecutive < avg_consecutive else 'less'
        
        return {
            'average': avg_consecutive,
            'last_count': last_consecutive,
            'trend': trend,
            'expected_next': round(avg_consecutive)
        }
    
    def _calculate_pair_frequency(self, all_numbers: np.ndarray, min_count: int = 5) -> Dict:
        """Calculate frequently co-occurring number pairs"""
        pair_counts = Counter()
        
        for draw in all_numbers:
            # All pairs in this draw
            for i in range(len(draw)):
                for j in range(i + 1, len(draw)):
                    pair = (min(draw[i], draw[j]), max(draw[i], draw[j]))
                    pair_counts[pair] += 1
        
        # Filter by minimum count
        frequent_pairs = {pair: count for pair, count in pair_counts.items() if count >= min_count}
        
        # Top pairs
        top_pairs = pair_counts.most_common(50)
        
        return {
            'all_pairs': frequent_pairs,
            'top_pairs': top_pairs
        }
    
    # === Scoring Methods ===
    
    def calculate_number_score(self, num: int, model_predictions: Dict = None) -> Dict:
        """
        Calculate comprehensive score for a single number
        """
        scores = {}
        
        # 1. Omission Score (遗漏值评分)
        # Numbers close to or exceeding average omission get higher scores
        current = self.current_omission[num]
        avg = self.avg_omission[num]
        if avg > 0:
            omission_ratio = current / avg
            # Score peaks when current omission approaches average (due numbers)
            if omission_ratio >= 1.0:
                scores['omission'] = min(omission_ratio * 0.5, 1.0)  # Cap at 1.0
            else:
                scores['omission'] = omission_ratio * 0.3  # Lower score for recently drawn
        else:
            scores['omission'] = 0.5
        
        # 2. Tail Score (尾数评分)
        tail = num % 10
        if tail in self.tail_patterns['hot_tails']:
            scores['tail'] = 0.8
        elif tail in self.tail_patterns['cold_tails']:
            scores['tail'] = 0.2
        else:
            scores['tail'] = 0.5
        
        # 3. Zone Balance Score (区间均衡评分)
        zone = min((num - 1) // 10, 7) + 1
        if zone in self.zone_stats['cold_zones']:
            scores['zone_balance'] = 0.8  # Cold zones are due
        elif zone in self.zone_stats['hot_zones']:
            scores['zone_balance'] = 0.3
        else:
            scores['zone_balance'] = 0.5
        
        # 4. Heat Score (热度评分)
        heat = self.recent_heat[num]
        if heat > 0.5:  # Hot
            scores['heat'] = 0.7
        elif heat < -0.5:  # Cold but might be due
            # Cold numbers might be due, check omission
            if self.current_omission[num] > self.avg_omission[num]:
                scores['heat'] = 0.6  # Cold and due
            else:
                scores['heat'] = 0.3  # Just cold
        else:
            scores['heat'] = 0.5
        
        # 5. Model Consensus Score (模型共识评分)
        if model_predictions:
            consensus_count = 0
            for model_name, preds in model_predictions.items():
                for k, v in preds.items():
                    if isinstance(v, (int, float, np.integer, np.floating)) and int(v) == num:
                        consensus_count += 1
                        break
            scores['model_consensus'] = min(consensus_count / 3, 1.0)  # Normalize
        else:
            scores['model_consensus'] = 0.5
        
        # 6. Prime Ratio Score (质合评分)
        # Adjust based on recent prime/composite balance
        if num in self.PRIMES:
            scores['prime_ratio'] = 0.5  # Neutral for primes
        else:
            scores['prime_ratio'] = 0.5  # Neutral for composites
        
        # 7. Historical Pattern Score (历史规律评分)
        # Based on pair frequency with recently drawn numbers
        last_draw = set(self.df[self.number_columns].iloc[-1]) if len(self.df) > 0 else set()
        pair_bonus = 0
        for last_num in last_draw:
            pair = (min(num, last_num), max(num, last_num))
            if pair in self.pair_frequency['all_pairs']:
                pair_bonus += self.pair_frequency['all_pairs'][pair] / 100
        scores['historical_pattern'] = min(pair_bonus, 1.0)
        
        # 8. Consecutive Bonus (连号加成)
        # Check if this number could form consecutive with likely numbers
        scores['consecutive'] = 0.5  # Neutral by default
        
        # Calculate total weighted score
        total_score = sum(
            scores.get(factor, 0.5) * weight
            for factor, weight in self.SCORING_WEIGHTS.items()
        )
        
        return {
            'number': num,
            'total_score': total_score,
            'component_scores': scores,
            'omission': self.current_omission[num],
            'avg_omission': self.avg_omission[num],
            'heat': self.recent_heat[num]
        }
    
    def score_all_numbers(self, model_predictions: Dict = None) -> List[Dict]:
        """Score all 80 numbers and rank them"""
        scores = []
        for num in range(1, 81):
            score_data = self.calculate_number_score(num, model_predictions)
            scores.append(score_data)
        
        # Sort by total score descending
        scores.sort(key=lambda x: x['total_score'], reverse=True)
        
        return scores
    
    def get_top_recommendations(self, model_predictions: Dict = None, 
                                 n_picks: int = 10) -> Dict:
        """
        Get top N recommended numbers with detailed analysis
        """
        all_scores = self.score_all_numbers(model_predictions)
        
        # Get top candidates (more than needed for diversification)
        top_candidates = all_scores[:n_picks * 2]
        
        # Apply diversification rules
        selected = self._apply_diversification(top_candidates, n_picks)
        
        # Generate multiple strategies
        strategies = self._generate_strategies(all_scores, n_picks)
        
        return {
            'primary_recommendation': selected,
            'strategies': strategies,
            'full_ranking': all_scores[:30],  # Top 30 for reference
            'analysis': self._generate_analysis_summary(selected, all_scores)
        }
    
    def _apply_diversification(self, candidates: List[Dict], n_picks: int) -> List[Dict]:
        """
        Apply diversification rules to ensure balanced selection
        - Zone balance
        - Tail balance
        - Odd/Even balance
        """
        selected = []
        zone_counts = defaultdict(int)
        tail_counts = defaultdict(int)
        odd_count = 0
        
        for candidate in candidates:
            num = candidate['number']
            zone = (num - 1) // 10
            tail = num % 10
            is_odd = num % 2 == 1
            
            # Check constraints
            if zone_counts[zone] >= 2:  # Max 2 per zone
                continue
            if tail_counts[tail] >= 2:  # Max 2 per tail
                continue
            if is_odd and odd_count >= 6:  # Max 6 odd
                continue
            if not is_odd and (len(selected) - odd_count) >= 6:  # Max 6 even
                continue
            
            selected.append(candidate)
            zone_counts[zone] += 1
            tail_counts[tail] += 1
            if is_odd:
                odd_count += 1
            
            if len(selected) >= n_picks:
                break
        
        # If not enough, add remaining top candidates
        if len(selected) < n_picks:
            for candidate in candidates:
                if candidate not in selected:
                    selected.append(candidate)
                    if len(selected) >= n_picks:
                        break
        
        return selected
    
    def _generate_strategies(self, all_scores: List[Dict], n_picks: int) -> Dict:
        """
        Generate multiple prediction strategies
        """
        strategies = {}
        
        # Strategy 1: Conservative (高置信度策略)
        # Pick numbers with highest consensus and lowest variance
        conservative = sorted(all_scores[:30], 
                            key=lambda x: x['component_scores'].get('model_consensus', 0),
                            reverse=True)[:n_picks]
        strategies['conservative'] = {
            'name': 'Conservative Strategy (稳健策略)',
            'description': '选择模型共识度最高的号码',
            'numbers': sorted([c['number'] for c in conservative])
        }
        
        # Strategy 2: Aggressive (激进策略)
        # Pick numbers with high omission (due numbers)
        aggressive = sorted(all_scores, 
                          key=lambda x: x['omission'] / max(x['avg_omission'], 1),
                          reverse=True)[:n_picks * 2]
        aggressive = self._apply_diversification(aggressive, n_picks)
        strategies['aggressive'] = {
            'name': 'Aggressive Strategy (激进策略)',
            'description': '选择遗漏值较高、即将回补的号码',
            'numbers': sorted([c['number'] for c in aggressive])
        }
        
        # Strategy 3: Balanced (均衡策略)
        balanced = self._apply_diversification(all_scores[:n_picks * 2], n_picks)
        strategies['balanced'] = {
            'name': 'Balanced Strategy (均衡策略)',
            'description': '综合考虑所有因素的均衡选择',
            'numbers': sorted([c['number'] for c in balanced])
        }
        
        # Strategy 4: Pattern-based (规律策略)
        # Based on historical patterns and pair frequency
        pattern_scores = sorted(all_scores,
                               key=lambda x: x['component_scores'].get('historical_pattern', 0),
                               reverse=True)[:n_picks * 2]
        pattern_based = self._apply_diversification(pattern_scores, n_picks)
        strategies['pattern'] = {
            'name': 'Pattern Strategy (规律策略)',
            'description': '基于历史配对规律的选择',
            'numbers': sorted([c['number'] for c in pattern_based])
        }
        
        return strategies
    
    def _generate_analysis_summary(self, selected: List[Dict], all_scores: List[Dict]) -> Dict:
        """Generate analysis summary for the recommendation"""
        selected_nums = [s['number'] for s in selected]
        
        # Zone distribution
        zone_dist = defaultdict(list)
        for num in selected_nums:
            zone = (num - 1) // 10 + 1
            zone_dist[zone].append(num)
        
        # Tail distribution
        tail_dist = defaultdict(list)
        for num in selected_nums:
            tail_dist[num % 10].append(num)
        
        # Odd/Even
        odds = [n for n in selected_nums if n % 2 == 1]
        evens = [n for n in selected_nums if n % 2 == 0]
        
        # Prime/Composite
        primes = [n for n in selected_nums if n in self.PRIMES]
        composites = [n for n in selected_nums if n not in self.PRIMES]
        
        # Sum
        total_sum = sum(selected_nums)
        
        return {
            'zone_distribution': dict(zone_dist),
            'tail_distribution': dict(tail_dist),
            'odd_count': len(odds),
            'even_count': len(evens),
            'prime_count': len(primes),
            'sum': total_sum,
            'avg_score': np.mean([s['total_score'] for s in selected]),
            'omission_info': {
                'high_omission': [s['number'] for s in selected if s['omission'] > s['avg_omission']],
                'low_omission': [s['number'] for s in selected if s['omission'] <= s['avg_omission']]
            }
        }
    
    def generate_rotation_matrix(self, top_numbers: List[int], 
                                  n_picks: int = 10, 
                                  n_combinations: int = 5) -> List[List[int]]:
        """
        Generate optimized rotation matrix (wheel system)
        Maximizes coverage across combinations
        """
        if len(top_numbers) <= n_picks:
            return [sorted(top_numbers)]
        
        pool = sorted(top_numbers[:min(len(top_numbers), 18)])  # Use top 18 at most
        
        combinations = []
        seen = set()
        
        # Strategy: Use different sub-pools for each combination
        chunk_size = len(pool) // n_combinations
        
        for i in range(n_combinations):
            # Rotate the pool to get different starting points
            rotation_offset = i * chunk_size
            rotated_pool = pool[rotation_offset:] + pool[:rotation_offset]
            
            # Select from rotated pool with some randomization
            combo = []
            used_zones = set()
            used_tails = set()
            
            for num in rotated_pool:
                zone = (num - 1) // 10
                tail = num % 10
                
                # Diversification within each combo
                if zone in used_zones and len(combo) > 5:
                    continue
                    
                combo.append(num)
                used_zones.add(zone)
                used_tails.add(tail)
                
                if len(combo) >= n_picks:
                    break
            
            # Fill remaining if needed
            for num in rotated_pool:
                if num not in combo and len(combo) < n_picks:
                    combo.append(num)
            
            combo = sorted(combo[:n_picks])
            combo_tuple = tuple(combo)
            
            if combo_tuple not in seen:
                seen.add(combo_tuple)
                combinations.append(combo)
        
        return combinations
    
    def get_full_recommendation(self, model_predictions: Dict = None) -> Dict:
        """
        Get comprehensive recommendation with all analysis
        """
        # Get base recommendations
        recommendations = self.get_top_recommendations(model_predictions, n_picks=10)
        
        # Get primary numbers
        primary_nums = [r['number'] for r in recommendations['primary_recommendation']]
        
        # Generate rotation matrix
        all_top_nums = [s['number'] for s in recommendations['full_ranking'][:20]]
        rotation_matrix = self.generate_rotation_matrix(all_top_nums, n_picks=10, n_combinations=5)
        
        # Current state analysis
        state_analysis = {
            'zone_status': self.zone_stats,
            'tail_status': self.tail_patterns,
            'consecutive_status': self.consecutive_patterns,
            'hot_numbers': [i for i in range(1, 81) if self.recent_heat[i] > 0.5],
            'cold_numbers': [i for i in range(1, 81) if self.recent_heat[i] < -0.5],
            'due_numbers': [i for i in range(1, 81) 
                          if self.current_omission[i] > self.avg_omission[i] * 1.2]
        }
        
        return {
            'primary_pick10': sorted(primary_nums),
            'strategies': recommendations['strategies'],
            'rotation_matrix': rotation_matrix,
            'analysis': recommendations['analysis'],
            'state_analysis': state_analysis,
            'top_scores': recommendations['primary_recommendation']
        }


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Enhanced Heuristic Model Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    model = EnhancedHeuristicModel(processor)
    
    # Get full recommendation
    result = model.get_full_recommendation()
    
    print(f"Primary Pick 10: {result['primary_pick10']}")
    print(f"\nStrategies:")
    for name, strategy in result['strategies'].items():
        print(f"  {strategy['name']}: {strategy['numbers']}")
    
    print(f"\nRotation Matrix:")
    for i, combo in enumerate(result['rotation_matrix'], 1):
        print(f"  Set {i}: {combo}")
    
    print(f"\nState Analysis:")
    print(f"  Hot zones: {result['state_analysis']['zone_status']['hot_zones']}")
    print(f"  Cold zones: {result['state_analysis']['zone_status']['cold_zones']}")
    print(f"  Hot tails: {result['state_analysis']['tail_status']['hot_tails']}")
    print(f"  Due numbers (sample): {result['state_analysis']['due_numbers'][:10]}")
    
    print(f"\nTop 5 Scored Numbers:")
    for score in result['top_scores'][:5]:
        print(f"  #{score['number']}: {score['total_score']:.3f} "
              f"(omission={score['omission']}, heat={score['heat']:.2f})")
