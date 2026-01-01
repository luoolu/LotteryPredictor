"""
Advanced Feature Engineering Module for KL8 Lottery Prediction
高级特征工程模块

Features:
- Consecutive Number Analysis (连号分析)
- Zone Analysis (区间分析)
- Sum Trend Analysis (和值走势)
- Parity & Size Trend (奇偶大小走势)
- Number Association Analysis (号码关联分析)
- Heat/Cold Cycle Analysis (冷热周期分析)
"""

import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Tuple
import config


class AdvancedFeatureEngine:
    """
    Advanced Feature Engineering for KL8 Prediction
    Generates comprehensive statistical features from historical data
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.number_columns = config.NUMBER_COLUMNS
        self.n_zones = 8  # Divide 1-80 into 8 zones of 10 numbers each
        
    def generate_all_features(self) -> pd.DataFrame:
        """
        Generate all advanced features
        Returns DataFrame with all new features
        """
        features = pd.DataFrame(index=self.df.index)
        
        # 1. Consecutive Number Features (连号特征)
        consecutive_features = self._create_consecutive_features()
        features = pd.concat([features, consecutive_features], axis=1)
        
        # 2. Zone Features (区间特征)
        zone_features = self._create_zone_features()
        features = pd.concat([features, zone_features], axis=1)
        
        # 3. Sum Trend Features (和值走势特征)
        sum_features = self._create_sum_trend_features()
        features = pd.concat([features, sum_features], axis=1)
        
        # 4. Parity & Size Trend (奇偶大小走势)
        parity_features = self._create_parity_size_features()
        features = pd.concat([features, parity_features], axis=1)
        
        # 5. Heat/Cold Cycle Features (冷热周期)
        heat_features = self._create_heat_cycle_features()
        features = pd.concat([features, heat_features], axis=1)
        
        # 6. Number Association Features (号码关联)
        association_features = self._create_association_features()
        features = pd.concat([features, association_features], axis=1)
        
        # 7. Prime/Composite Features (质合特征)
        prime_features = self._create_prime_composite_features()
        features = pd.concat([features, prime_features], axis=1)
        
        # 8. Hundred Digit Pattern (十位走势)
        hundred_features = self._create_hundred_digit_features()
        features = pd.concat([features, hundred_features], axis=1)
        
        # Fill any NaN values
        features = features.bfill().ffill().fillna(0)
        
        return features
    
    def _create_consecutive_features(self) -> pd.DataFrame:
        """
        Consecutive Number Analysis (连号分析)
        - Count of consecutive pairs in each draw
        - Maximum consecutive length
        - Consecutive number positions
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        
        consecutive_counts = []
        max_consecutive_lengths = []
        consecutive_positions = []
        
        for draw in all_numbers:
            sorted_draw = sorted(draw)
            count = 0
            max_len = 1
            current_len = 1
            positions = []
            
            for i in range(1, len(sorted_draw)):
                if sorted_draw[i] == sorted_draw[i-1] + 1:
                    count += 1
                    current_len += 1
                    positions.append(i-1)
                else:
                    max_len = max(max_len, current_len)
                    current_len = 1
            
            max_len = max(max_len, current_len)
            consecutive_counts.append(count)
            max_consecutive_lengths.append(max_len)
            consecutive_positions.append(len(positions))
        
        features['consecutive_pairs'] = consecutive_counts
        features['max_consecutive_len'] = max_consecutive_lengths
        features['consecutive_positions'] = consecutive_positions
        
        # Rolling statistics
        features['consecutive_rolling_mean_5'] = features['consecutive_pairs'].rolling(5, min_periods=1).mean()
        features['consecutive_rolling_mean_10'] = features['consecutive_pairs'].rolling(10, min_periods=1).mean()
        
        return features
    
    def _create_zone_features(self) -> pd.DataFrame:
        """
        Zone Analysis (区间分析)
        Divide 1-80 into 8 zones: [1-10], [11-20], ..., [71-80]
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        
        zone_counts = np.zeros((len(all_numbers), self.n_zones))
        
        for i, draw in enumerate(all_numbers):
            for num in draw:
                zone_idx = min((num - 1) // 10, self.n_zones - 1)
                zone_counts[i, zone_idx] += 1
        
        # Zone distribution features
        for z in range(self.n_zones):
            features[f'zone_{z+1}_count'] = zone_counts[:, z]
        
        # Zone balance score (0 = perfectly balanced, higher = imbalanced)
        # Perfect balance would be 20/8 = 2.5 per zone
        perfect_balance = 20 / self.n_zones
        zone_std = np.std(zone_counts, axis=1)
        features['zone_balance_std'] = zone_std
        features['zone_imbalance_score'] = np.sum(np.abs(zone_counts - perfect_balance), axis=1)
        
        # Most/Least frequent zones
        features['most_freq_zone'] = np.argmax(zone_counts, axis=1) + 1
        features['least_freq_zone'] = np.argmin(zone_counts, axis=1) + 1
        
        # Zone entropy (information content)
        zone_probs = zone_counts / 20.0
        zone_entropy = -np.sum(np.where(zone_probs > 0, zone_probs * np.log2(zone_probs + 1e-10), 0), axis=1)
        features['zone_entropy'] = zone_entropy
        
        return features
    
    def _create_sum_trend_features(self) -> pd.DataFrame:
        """
        Sum Trend Analysis (和值走势分析)
        """
        features = pd.DataFrame(index=self.df.index)
        
        # Calculate sum for each draw
        sums = self.df[self.number_columns].sum(axis=1)
        features['sum_value'] = sums
        
        # Sum statistics
        features['sum_rolling_mean_5'] = sums.rolling(5, min_periods=1).mean()
        features['sum_rolling_mean_10'] = sums.rolling(10, min_periods=1).mean()
        features['sum_rolling_mean_30'] = sums.rolling(30, min_periods=1).mean()
        features['sum_rolling_std_10'] = sums.rolling(10, min_periods=1).std()
        
        # Sum deviation from mean
        overall_mean = sums.mean()
        features['sum_deviation'] = sums - overall_mean
        features['sum_deviation_pct'] = (sums - overall_mean) / overall_mean * 100
        
        # Sum change (momentum)
        features['sum_change'] = sums.diff()
        features['sum_change_pct'] = sums.pct_change() * 100
        
        # Sum in range
        # Typical KL8 sum range: 800-920 is "normal"
        features['sum_zone'] = pd.cut(sums, bins=[0, 750, 850, 950, 2000], labels=[0, 1, 2, 3]).astype(int)
        
        return features
    
    def _create_parity_size_features(self) -> pd.DataFrame:
        """
        Parity (Odd/Even) and Size (Big/Small) Analysis
        奇偶大小分析
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        
        odd_counts = []
        big_counts = []
        
        for draw in all_numbers:
            odd_count = sum(1 for n in draw if n % 2 == 1)
            big_count = sum(1 for n in draw if n > 40)
            odd_counts.append(odd_count)
            big_counts.append(big_count)
        
        features['odd_count'] = odd_counts
        features['even_count'] = 20 - np.array(odd_counts)
        features['big_count'] = big_counts
        features['small_count'] = 20 - np.array(big_counts)
        
        # Ratios
        features['odd_ratio'] = np.array(odd_counts) / 20.0
        features['big_ratio'] = np.array(big_counts) / 20.0
        
        # Rolling statistics
        features['odd_rolling_mean_5'] = features['odd_count'].rolling(5, min_periods=1).mean()
        features['odd_rolling_mean_10'] = features['odd_count'].rolling(10, min_periods=1).mean()
        features['big_rolling_mean_5'] = features['big_count'].rolling(5, min_periods=1).mean()
        features['big_rolling_mean_10'] = features['big_count'].rolling(10, min_periods=1).mean()
        
        # Parity-Size combination (形态组合)
        # 0: Small-Even, 1: Small-Odd, 2: Big-Even, 3: Big-Odd
        parity_size_combo = []
        for draw in all_numbers:
            combo = [0, 0, 0, 0]
            for n in draw:
                is_odd = n % 2 == 1
                is_big = n > 40
                idx = (1 if is_big else 0) * 2 + (1 if is_odd else 0)
                combo[idx] += 1
            parity_size_combo.append(combo)
        
        combo_arr = np.array(parity_size_combo)
        features['small_even_count'] = combo_arr[:, 0]
        features['small_odd_count'] = combo_arr[:, 1]
        features['big_even_count'] = combo_arr[:, 2]
        features['big_odd_count'] = combo_arr[:, 3]
        
        return features
    
    def _create_heat_cycle_features(self) -> pd.DataFrame:
        """
        Heat/Cold Cycle Analysis (冷热周期分析)
        Track hot/cold cycles for all 80 numbers
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        n_draws = len(all_numbers)
        
        # Calculate current heat index for each number (based on recent frequency)
        window = 10  # Last 10 draws
        heat_indices = np.zeros((n_draws, 80))
        
        for i in range(n_draws):
            start_idx = max(0, i - window + 1)
            recent_draws = all_numbers[start_idx:i+1]
            
            for num in range(1, 81):
                count = sum(1 for draw in recent_draws for n in draw if n == num)
                # Expected frequency in window: window * 20 / 80 = window * 0.25
                expected = len(recent_draws) * 0.25
                heat_indices[i, num-1] = count / max(expected, 0.1) - 1  # Normalized heat index
        
        # Aggregate heat features
        features['avg_heat_index'] = np.mean(heat_indices, axis=1)
        features['max_heat_index'] = np.max(heat_indices, axis=1)
        features['min_heat_index'] = np.min(heat_indices, axis=1)
        features['heat_std'] = np.std(heat_indices, axis=1)
        
        # Count of hot/cold numbers
        features['hot_number_count'] = np.sum(heat_indices > 1, axis=1)  # Numbers appearing >2x expected
        features['cold_number_count'] = np.sum(heat_indices < -0.5, axis=1)  # Numbers appearing <0.5x expected
        
        # Store heat indices for top zones (compressed)
        for z in range(self.n_zones):
            zone_start = z * 10
            zone_end = (z + 1) * 10
            features[f'zone_{z+1}_heat'] = np.mean(heat_indices[:, zone_start:zone_end], axis=1)
        
        return features
    
    def _create_association_features(self) -> pd.DataFrame:
        """
        Number Association Analysis (号码关联分析)
        Analyze co-occurrence patterns
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        n_draws = len(all_numbers)
        
        # Neighbor analysis: count adjacent numbers (±1)
        neighbor_counts = []
        gap_counts = []  # Numbers with gap of exactly 2
        
        for draw in all_numbers:
            sorted_draw = sorted(draw)
            neighbors = 0
            gaps = 0
            for i in range(len(sorted_draw) - 1):
                diff = sorted_draw[i+1] - sorted_draw[i]
                if diff == 1:
                    neighbors += 1
                elif diff == 2:
                    gaps += 1
            neighbor_counts.append(neighbors)
            gap_counts.append(gaps)
        
        features['neighbor_pairs'] = neighbor_counts
        features['gap_2_pairs'] = gap_counts
        
        # Repeated number pattern from last draw
        repeated_from_last = [0]  # First draw has no previous
        for i in range(1, n_draws):
            prev_set = set(all_numbers[i-1])
            curr_set = set(all_numbers[i])
            repeated = len(prev_set & curr_set)
            repeated_from_last.append(repeated)
        
        features['repeated_from_last'] = repeated_from_last
        features['repeated_rolling_mean_5'] = pd.Series(repeated_from_last).rolling(5, min_periods=1).mean().values
        
        # Pair repetition from last N draws
        for lookback in [3, 5, 10]:
            repeated_counts = [0] * lookback
            for i in range(lookback, n_draws):
                all_prev = set()
                for j in range(i - lookback, i):
                    all_prev.update(all_numbers[j])
                curr_set = set(all_numbers[i])
                repeated = len(all_prev & curr_set)
                repeated_counts.append(repeated)
            features[f'repeated_from_last_{lookback}'] = repeated_counts
        
        return features
    
    def _create_prime_composite_features(self) -> pd.DataFrame:
        """
        Prime/Composite Number Analysis (质合分析)
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        
        # Primes between 1-80
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
        
        prime_counts = []
        for draw in all_numbers:
            count = sum(1 for n in draw if n in primes)
            prime_counts.append(count)
        
        features['prime_count'] = prime_counts
        features['composite_count'] = 20 - np.array(prime_counts)
        features['prime_ratio'] = np.array(prime_counts) / 20.0
        
        # Rolling
        features['prime_rolling_mean_5'] = features['prime_count'].rolling(5, min_periods=1).mean()
        features['prime_rolling_mean_10'] = features['prime_count'].rolling(10, min_periods=1).mean()
        
        return features
    
    def _create_hundred_digit_features(self) -> pd.DataFrame:
        """
        Tens Digit Distribution (十位分布)
        Analyze distribution of tens digit (0-7)
        """
        features = pd.DataFrame(index=self.df.index)
        all_numbers = self.df[self.number_columns].values
        
        tens_dist = np.zeros((len(all_numbers), 8))  # 0-7 tens digits
        
        for i, draw in enumerate(all_numbers):
            for num in draw:
                tens = (num - 1) // 10  # 0-7
                tens_dist[i, tens] += 1
        
        # Tens digit distribution
        for t in range(8):
            features[f'tens_{t}_count'] = tens_dist[:, t]
        
        # Most/Least frequent tens digit
        features['most_freq_tens'] = np.argmax(tens_dist, axis=1)
        features['least_freq_tens'] = np.argmin(tens_dist, axis=1)
        
        # Tens balance
        perfect_balance = 20 / 8
        features['tens_imbalance'] = np.std(tens_dist, axis=1)
        
        return features
    
    # === Analysis Methods for Prediction ===
    
    def get_current_analysis(self) -> Dict:
        """
        Get current state analysis for prediction
        Returns analysis of the latest state
        """
        if len(self.df) < 1:
            return {}
        
        # Generate features for latest data point
        all_features = self.generate_all_features()
        latest = all_features.iloc[-1].to_dict()
        
        # Trend analysis
        trends = {}
        for col in ['consecutive_pairs', 'zone_balance_std', 'sum_value', 'odd_count', 'big_count', 'prime_count']:
            if col in all_features.columns:
                recent_5 = all_features[col].tail(5).values
                if len(recent_5) >= 2:
                    trend = 'up' if recent_5[-1] > recent_5[0] else ('down' if recent_5[-1] < recent_5[0] else 'stable')
                    trends[col] = trend
        
        return {
            'latest_features': latest,
            'trends': trends,
            'recommendations': self._generate_feature_recommendations(latest, trends)
        }
    
    def _generate_feature_recommendations(self, latest: Dict, trends: Dict) -> Dict:
        """Generate recommendations based on features"""
        recommendations = {}
        
        # Zone recommendation
        zone_counts = [latest.get(f'zone_{z+1}_count', 0) for z in range(8)]
        cold_zones = [z+1 for z, c in enumerate(zone_counts) if c < 2]
        hot_zones = [z+1 for z, c in enumerate(zone_counts) if c > 3]
        recommendations['cold_zones'] = cold_zones
        recommendations['hot_zones'] = hot_zones
        
        # Consecutive recommendation
        if latest.get('consecutive_pairs', 0) < latest.get('consecutive_rolling_mean_10', 0):
            recommendations['consecutive'] = 'expect_more'
        else:
            recommendations['consecutive'] = 'expect_less'
        
        # Parity recommendation
        if latest.get('odd_count', 10) < 9:
            recommendations['parity'] = 'favor_odd'
        elif latest.get('odd_count', 10) > 11:
            recommendations['parity'] = 'favor_even'
        else:
            recommendations['parity'] = 'balanced'
        
        # Size recommendation
        if latest.get('big_count', 10) < 9:
            recommendations['size'] = 'favor_big'
        elif latest.get('big_count', 10) > 11:
            recommendations['size'] = 'favor_small'
        else:
            recommendations['size'] = 'balanced'
        
        return recommendations


if __name__ == "__main__":
    # Test the feature engine
    from data_processor import DataProcessor
    
    processor = DataProcessor()
    processor.load_data()
    
    engine = AdvancedFeatureEngine(processor.df)
    features = engine.generate_all_features()
    
    print("=== Advanced Feature Engine Test ===")
    print(f"Total features generated: {len(features.columns)}")
    print(f"\nFeature columns:")
    for col in features.columns:
        print(f"  - {col}")
    
    print(f"\nSample (last row):")
    print(features.tail(1).T)
    
    # Test current analysis
    analysis = engine.get_current_analysis()
    print(f"\nCurrent Analysis:")
    print(f"  Trends: {analysis['trends']}")
    print(f"  Recommendations: {analysis['recommendations']}")
