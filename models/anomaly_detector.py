"""
Statistical Anomaly Detector for KL8 Lottery (统计异常检测器)

Advanced statistical analysis to detect potential non-random patterns:
1. Chi-Square Test - Number frequency uniformity
2. Pair Co-occurrence Analysis - Number pair anomalies
3. Entropy Analysis - Information entropy of sequences
4. Autocorrelation Test - Time series dependencies
5. Zone/Tail Distribution Tests
6. Position Sensitivity Analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass
from scipy import stats
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class AnomalyResult:
    """Result of an anomaly detection test"""
    test_name: str
    p_value: float
    is_significant: bool  # p < 0.05
    is_highly_significant: bool  # p < 0.01
    description: str
    details: Dict


class StatisticalAnomalyDetector:
    """
    Comprehensive statistical anomaly detection for lottery data.
    统计异常检测器 - 检测数据中的非随机模式
    """
    
    SIGNIFICANCE_LEVEL = 0.05
    HIGH_SIGNIFICANCE_LEVEL = 0.01
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        self.n_draws = len(self.all_numbers)
        
        # Cache computed results
        self._anomaly_results = {}
        self._biased_numbers = None
        self._biased_pairs = None
    
    def chi_square_frequency_test(self) -> AnomalyResult:
        """
        Test if number frequencies follow uniform distribution.
        
        Under true randomness, each number should appear with equal probability.
        Expected appearance per number = n_draws * 20 / 80 = n_draws / 4
        """
        # Count frequency of each number
        freq = Counter()
        for draw in self.all_numbers:
            for num in draw:
                freq[num] += 1
        
        # Expected frequency under uniform distribution
        expected_freq = self.n_draws * 20 / 80
        
        # Observed frequencies for all 80 numbers
        observed = np.array([freq.get(i, 0) for i in range(1, 81)])
        expected = np.array([expected_freq] * 80)
        
        # Chi-square test
        chi2, p_value = stats.chisquare(observed, expected)
        
        # Find most biased numbers
        z_scores = (observed - expected) / np.sqrt(expected)
        most_overrepresented = [(i+1, z_scores[i], observed[i]) for i in np.argsort(z_scores)[-5:]]
        most_underrepresented = [(i+1, z_scores[i], observed[i]) for i in np.argsort(z_scores)[:5]]
        
        result = AnomalyResult(
            test_name="Chi-Square Frequency Test",
            p_value=p_value,
            is_significant=p_value < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=p_value < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Tests if 80 numbers appear with equal frequency. Chi2={chi2:.2f}, p={p_value:.4f}",
            details={
                'chi2': chi2,
                'expected_freq': expected_freq,
                'observed_freq': dict(freq),
                'z_scores': dict(zip(range(1, 81), z_scores)),
                'overrepresented': most_overrepresented,
                'underrepresented': most_underrepresented
            }
        )
        
        self._anomaly_results['chi_square'] = result
        return result
    
    def pair_cooccurrence_test(self, sample_pairs: int = 500) -> AnomalyResult:
        """
        Test if number pairs co-occur more/less frequently than expected.
        
        Under true randomness, P(A and B both drawn) = (20/80) * (19/79)
        """
        # Count pair co-occurrences
        pair_counts = defaultdict(int)
        for draw in self.all_numbers:
            draw_set = set(draw)
            for i, num1 in enumerate(draw):
                for num2 in draw[i+1:]:
                    key = (min(num1, num2), max(num1, num2))
                    pair_counts[key] += 1
        
        # Expected co-occurrence under uniformity
        # For any pair (A, B), P(both in draw) = C(78,18) / C(80,20) ≈ 0.237
        expected_pair = self.n_draws * (20/80) * (19/79)
        
        # Calculate z-scores for all pairs
        all_pairs_z = []
        for pair, obs in pair_counts.items():
            z = (obs - expected_pair) / np.sqrt(expected_pair * (1 - 20/80 * 19/79))
            all_pairs_z.append((pair, z, obs))
        
        # Sort by absolute z-score
        all_pairs_z.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Top anomalous pairs
        top_positive = [(p, z, o) for p, z, o in all_pairs_z if z > 0][:10]
        top_negative = [(p, z, o) for p, z, o in all_pairs_z if z < 0][:10]
        
        # Overall chi-square for pairs
        observed_pairs = [pair_counts.get((i, j), 0) for i in range(1, 80) for j in range(i+1, 81)]
        chi2, p_value = stats.chisquare(observed_pairs, [expected_pair] * len(observed_pairs))
        
        result = AnomalyResult(
            test_name="Pair Co-occurrence Test",
            p_value=p_value,
            is_significant=p_value < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=p_value < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Tests if number pairs appear together at expected rate. Chi2={chi2:.2f}, p={p_value:.6f}",
            details={
                'chi2': chi2,
                'expected_pair_freq': expected_pair,
                'most_frequent_pairs': top_positive,
                'least_frequent_pairs': top_negative,
                'total_pairs_analyzed': len(pair_counts)
            }
        )
        
        self._anomaly_results['pair_cooccurrence'] = result
        return result
    
    def entropy_analysis(self) -> AnomalyResult:
        """
        Calculate entropy of the lottery sequence.
        
        Under true randomness, entropy should be close to theoretical maximum.
        """
        # Flatten all numbers and calculate empirical probability
        all_nums = self.all_numbers.flatten()
        freq = Counter(all_nums)
        total = len(all_nums)
        
        # Calculate entropy
        probs = np.array([freq.get(i, 0) / total for i in range(1, 81)])
        probs = probs[probs > 0]  # Remove zeros
        entropy = -np.sum(probs * np.log2(probs))
        
        # Theoretical max entropy for uniform distribution over 80 numbers
        theoretical_max = np.log2(80)
        
        # Entropy efficiency
        efficiency = entropy / theoretical_max
        
        # Also calculate zone entropy (8 zones)
        zone_freq = Counter()
        for num in all_nums:
            zone_freq[(num - 1) // 10] += 1
        zone_probs = np.array([zone_freq.get(z, 0) / total for z in range(8)])
        zone_probs = zone_probs[zone_probs > 0]
        zone_entropy = -np.sum(zone_probs * np.log2(zone_probs))
        zone_theoretical = np.log2(8)
        zone_efficiency = zone_entropy / zone_theoretical
        
        result = AnomalyResult(
            test_name="Entropy Analysis",
            p_value=1 - efficiency,  # Lower efficiency = more anomalous
            is_significant=efficiency < 0.99,
            is_highly_significant=efficiency < 0.98,
            description=f"Entropy efficiency: {efficiency:.4f} (1.0 = perfectly uniform)",
            details={
                'entropy': entropy,
                'theoretical_max': theoretical_max,
                'efficiency': efficiency,
                'zone_entropy': zone_entropy,
                'zone_theoretical': zone_theoretical,
                'zone_efficiency': zone_efficiency
            }
        )
        
        self._anomaly_results['entropy'] = result
        return result
    
    def autocorrelation_test(self, max_lag: int = 10) -> AnomalyResult:
        """
        Test for autocorrelation in the sequence.
        
        Under true randomness, there should be no correlation between draws.
        """
        # Create a time series: sum of numbers per draw
        sums = [np.sum(draw) for draw in self.all_numbers]
        
        # Calculate autocorrelation for different lags
        autocorr = []
        for lag in range(1, max_lag + 1):
            if len(sums) > lag:
                corr = np.corrcoef(sums[:-lag], sums[lag:])[0, 1]
                autocorr.append((lag, corr))
        
        # Also test for number persistence (same number appearing in consecutive draws)
        persistence_counts = Counter()
        for i in range(len(self.all_numbers) - 1):
            current_set = set(self.all_numbers[i])
            next_set = set(self.all_numbers[i + 1])
            overlap = len(current_set & next_set)
            persistence_counts[overlap] += 1
        
        # Expected overlap under randomness = 20 * 20/80 = 5
        expected_overlap = 20 * 20 / 80
        observed_overlaps = [persistence_counts.get(i, 0) for i in range(21)]
        
        # Chi-square test for overlap distribution
        # Expected distribution is hypergeometric
        expected_dist = []
        for k in range(21):
            # Probability of k overlaps
            prob = stats.hypergeom.pmf(k, 80, 20, 20)
            expected_dist.append(prob * (self.n_draws - 1))
        
        chi2, p_value = stats.chisquare(observed_overlaps, expected_dist)
        
        result = AnomalyResult(
            test_name="Autocorrelation Test",
            p_value=p_value,
            is_significant=p_value < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=p_value < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Tests for dependencies between consecutive draws. Chi2={chi2:.2f}, p={p_value:.4f}",
            details={
                'sum_autocorrelation': autocorr,
                'persistence_distribution': dict(persistence_counts),
                'expected_overlap': expected_overlap,
                'actual_mean_overlap': np.mean([k * v for k, v in persistence_counts.items()]) / (self.n_draws - 1),
                'chi2': chi2
            }
        )
        
        self._anomaly_results['autocorrelation'] = result
        return result
    
    def zone_distribution_test(self) -> AnomalyResult:
        """
        Test if zone (1-10, 11-20, ..., 71-80) distribution is uniform.
        """
        # Count numbers in each zone
        zone_freq = Counter()
        for draw in self.all_numbers:
            for num in draw:
                zone_freq[(num - 1) // 10] += 1
        
        # Expected: each zone should have equal frequency
        total_numbers = self.n_draws * 20
        expected_per_zone = total_numbers / 8
        
        observed = [zone_freq.get(z, 0) for z in range(8)]
        expected = [expected_per_zone] * 8
        
        chi2, p_value = stats.chisquare(observed, expected)
        
        # Z-scores for each zone
        z_scores = [(observed[z] - expected_per_zone) / np.sqrt(expected_per_zone) for z in range(8)]
        
        result = AnomalyResult(
            test_name="Zone Distribution Test",
            p_value=p_value,
            is_significant=p_value < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=p_value < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Tests if 8 zones have equal representation. Chi2={chi2:.2f}, p={p_value:.4f}",
            details={
                'chi2': chi2,
                'zone_frequencies': dict(zone_freq),
                'expected_per_zone': expected_per_zone,
                'zone_z_scores': {z: z_scores[z] for z in range(8)}
            }
        )
        
        self._anomaly_results['zone_distribution'] = result
        return result
    
    def tail_distribution_test(self) -> AnomalyResult:
        """
        Test if tail (last digit 0-9) distribution is uniform.
        """
        tail_freq = Counter()
        for draw in self.all_numbers:
            for num in draw:
                tail_freq[num % 10] += 1
        
        total_numbers = self.n_draws * 20
        expected_per_tail = total_numbers / 10
        
        observed = [tail_freq.get(t, 0) for t in range(10)]
        expected = [expected_per_tail] * 10
        
        chi2, p_value = stats.chisquare(observed, expected)
        
        z_scores = [(observed[t] - expected_per_tail) / np.sqrt(expected_per_tail) for t in range(10)]
        
        result = AnomalyResult(
            test_name="Tail Distribution Test",
            p_value=p_value,
            is_significant=p_value < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=p_value < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Tests if last digits (0-9) have equal representation. Chi2={chi2:.2f}, p={p_value:.4f}",
            details={
                'chi2': chi2,
                'tail_frequencies': dict(tail_freq),
                'expected_per_tail': expected_per_tail,
                'tail_z_scores': {t: z_scores[t] for t in range(10)}
            }
        )
        
        self._anomaly_results['tail_distribution'] = result
        return result
    
    def sum_distribution_test(self) -> AnomalyResult:
        """
        Test if sum values follow expected distribution.
        Expected sum under uniformity: mean = 20 * 40.5 = 810
        """
        sums = [np.sum(draw) for draw in self.all_numbers]
        
        observed_mean = np.mean(sums)
        observed_std = np.std(sums)
        
        # Theoretical mean and std for sum of 20 numbers from 1-80 without replacement
        # Mean = 20 * (80+1)/2 = 810
        # Variance calculation is complex, approximate with simulation or formula
        expected_mean = 20 * 40.5  # 810
        
        # Shapiro-Wilk test for normality (using sample)
        sample = np.random.choice(sums, min(100, len(sums)), replace=False)
        _, shapiro_p = stats.shapiro(sample)
        
        # T-test against expected mean
        t_stat, t_p = stats.ttest_1samp(sums, expected_mean)
        
        result = AnomalyResult(
            test_name="Sum Distribution Test",
            p_value=t_p,
            is_significant=t_p < self.SIGNIFICANCE_LEVEL,
            is_highly_significant=t_p < self.HIGH_SIGNIFICANCE_LEVEL,
            description=f"Observed mean sum: {observed_mean:.1f} vs expected {expected_mean}. t-test p={t_p:.4f}",
            details={
                'observed_mean': observed_mean,
                'expected_mean': expected_mean,
                'observed_std': observed_std,
                't_statistic': t_stat,
                'shapiro_normality_p': shapiro_p,
                'sum_range': (min(sums), max(sums))
            }
        )
        
        self._anomaly_results['sum_distribution'] = result
        return result
    
    def run_all_tests(self) -> Dict[str, AnomalyResult]:
        """Run all anomaly detection tests"""
        print("Running comprehensive statistical anomaly detection...")
        
        results = {
            'chi_square': self.chi_square_frequency_test(),
            'pair_cooccurrence': self.pair_cooccurrence_test(),
            'entropy': self.entropy_analysis(),
            'autocorrelation': self.autocorrelation_test(),
            'zone_distribution': self.zone_distribution_test(),
            'tail_distribution': self.tail_distribution_test(),
            'sum_distribution': self.sum_distribution_test(),
        }
        
        return results
    
    def get_biased_numbers(self, threshold_z: float = 2.0) -> Dict[str, List[int]]:
        """
        Get numbers with significant bias based on Chi-Square test.
        
        Args:
            threshold_z: Z-score threshold for significance (default 2.0 = ~95% CI)
        
        Returns:
            Dict with 'overrepresented' and 'underrepresented' numbers
        """
        if 'chi_square' not in self._anomaly_results:
            self.chi_square_frequency_test()
        
        z_scores = self._anomaly_results['chi_square'].details['z_scores']
        
        overrepresented = [num for num, z in z_scores.items() if z > threshold_z]
        underrepresented = [num for num, z in z_scores.items() if z < -threshold_z]
        
        self._biased_numbers = {
            'overrepresented': sorted(overrepresented),
            'underrepresented': sorted(underrepresented),
            'z_scores': z_scores
        }
        
        return self._biased_numbers
    
    def get_biased_pairs(self, threshold_z: float = 2.5) -> Dict[str, List[Tuple]]:
        """
        Get number pairs with significant bias.
        """
        if 'pair_cooccurrence' not in self._anomaly_results:
            self.pair_cooccurrence_test()
        
        details = self._anomaly_results['pair_cooccurrence'].details
        
        return {
            'frequent_pairs': details['most_frequent_pairs'],
            'rare_pairs': details['least_frequent_pairs']
        }
    
    def format_report(self) -> str:
        """Generate comprehensive anomaly detection report"""
        results = self.run_all_tests()
        
        lines = []
        lines.append("# 🔬 Statistical Anomaly Detection Report")
        lines.append("# 统计异常检测报告\n")
        lines.append(f"**Analyzed:** {self.n_draws} draws\n")
        
        # Summary table
        lines.append("## Summary")
        lines.append("")
        lines.append("| Test | p-value | Significant? | Highly Sig? |")
        lines.append("|------|---------|--------------|-------------|")
        
        for name, result in results.items():
            sig = "✅ YES" if result.is_significant else "❌ No"
            highly_sig = "🔥 YES" if result.is_highly_significant else "❌ No"
            lines.append(f"| {result.test_name} | {result.p_value:.4f} | {sig} | {highly_sig} |")
        
        lines.append("")
        
        # Count significant results
        sig_count = sum(1 for r in results.values() if r.is_significant)
        lines.append(f"**Significant anomalies found: {sig_count}/{len(results)}**\n")
        
        # Detailed findings
        lines.append("## Detailed Findings\n")
        
        for name, result in results.items():
            if result.is_significant or result.is_highly_significant:
                lines.append(f"### {result.test_name}")
                lines.append(f"*{result.description}*\n")
                
                if 'overrepresented' in result.details:
                    lines.append(f"**过度出现的号码 (Overrepresented):** {result.details['overrepresented']}")
                    lines.append(f"**出现不足的号码 (Underrepresented):** {result.details['underrepresented']}")
                
                if 'most_frequent_pairs' in result.details:
                    lines.append(f"**最常共现的号码对:** {result.details['most_frequent_pairs'][:5]}")
                
                if 'zone_z_scores' in result.details:
                    z_scores = result.details['zone_z_scores']
                    biased_zones = [(z, s) for z, s in z_scores.items() if abs(s) > 2]
                    if biased_zones:
                        lines.append(f"**偏差区间:** {biased_zones}")
                
                lines.append("")
        
        # Biased numbers recommendation
        biased = self.get_biased_numbers()
        if biased['overrepresented'] or biased['underrepresented']:
            lines.append("## 🎯 Bias-Adjusted Recommendations")
            lines.append("")
            if biased['overrepresented']:
                lines.append(f"**热门偏差号码 (Favor these):** `{biased['overrepresented']}`")
            if biased['underrepresented']:
                lines.append(f"**冷门偏差号码 (Also consider):** `{biased['underrepresented']}`")
        
        return "\n".join(lines)


class BiasAwarePredictor:
    """
    Prediction strategy that incorporates detected statistical biases.
    基于统计偏差的预测策略
    """
    
    def __init__(self, detector: StatisticalAnomalyDetector):
        self.detector = detector
        self._run_analysis()
    
    def _run_analysis(self):
        """Run all analyses"""
        self.detector.run_all_tests()
        self.biased_numbers = self.detector.get_biased_numbers(threshold_z=1.5)
        self.biased_pairs = self.detector.get_biased_pairs(threshold_z=2.0)
    
    def get_bias_adjusted_scores(self) -> Dict[int, float]:
        """
        Get adjusted scores for each number based on detected biases.
        
        Strategy: Favor overrepresented numbers (momentum) 
                  OR underrepresented numbers (mean reversion)
        We use momentum by default (if bias is real, it will continue)
        """
        z_scores = self.biased_numbers['z_scores']
        
        # Normalize z-scores to 0-1 range
        z_values = np.array(list(z_scores.values()))
        min_z, max_z = z_values.min(), z_values.max()
        
        scores = {}
        for num in range(1, 81):
            z = z_scores[num]
            # Normalize to 0-1, higher z = higher score (momentum strategy)
            normalized = (z - min_z) / (max_z - min_z) if max_z > min_z else 0.5
            scores[num] = normalized
        
        return scores
    
    def get_recommendations(self, pick_count: int = 10, strategy: str = 'momentum') -> List[int]:
        """
        Get recommended numbers based on detected biases.
        
        Args:
            pick_count: Number of picks
            strategy: 'momentum' (favor frequent) or 'reversion' (favor rare)
        """
        scores = self.get_bias_adjusted_scores()
        
        if strategy == 'reversion':
            # Invert scores for mean reversion strategy
            scores = {num: 1 - score for num, score in scores.items()}
        
        # Sort by score
        sorted_nums = sorted(scores.keys(), key=lambda x: -scores[x])
        
        return sorted_nums[:pick_count]


if __name__ == "__main__":
    print("=" * 70)
    print("Statistical Anomaly Detector - 统计异常检测器")
    print("=" * 70)
    
    detector = StatisticalAnomalyDetector()
    
    # Run all tests
    results = detector.run_all_tests()
    
    print("\n" + detector.format_report())
    
    # Show bias-aware predictions
    print("\n" + "=" * 70)
    print("Bias-Aware Predictions")
    print("=" * 70)
    
    predictor = BiasAwarePredictor(detector)
    
    momentum_picks = predictor.get_recommendations(10, strategy='momentum')
    reversion_picks = predictor.get_recommendations(10, strategy='reversion')
    
    print(f"\n动量策略 (Momentum - 追热): {momentum_picks}")
    print(f"回归策略 (Reversion - 追冷): {reversion_picks}")
