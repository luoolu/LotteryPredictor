"""
Strategy Backtest Framework - 策略回测框架

对各种预测策略进行历史回测验证

Author: LotteryPredictor Research Team
Date: 2026-01-15
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class BacktestResult:
    """回测结果"""
    strategy_name: str
    total_predictions: int
    total_hits: int
    avg_hits_per_draw: float
    perfect_hit_rate: float  # 10/10 命中率
    hit_distribution: Dict[int, int]  # hits -> count
    baseline_avg: float
    improvement: float  # 相对于基线的提升


class SimpleBacktester:
    """
    简化回测器

    不依赖复杂的数据处理器，直接使用CSV数据
    """

    def __init__(self, data_file: str = None):
        """初始化回测器"""
        if data_file is None:
            data_file = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'data', 'kl8', 'kl8_data.csv'
            )

        self.data_file = data_file
        self.draws = []
        self._load_data()

    def _load_data(self):
        """加载历史开奖数据"""
        try:
            with open(self.data_file, 'r') as f:
                lines = f.readlines()

            # 跳过标题行
            for line in lines[1:]:
                # 处理带引号的CSV格式
                parts = []
                current = ""
                in_quotes = False
                for char in line.strip():
                    if char == '"':
                        in_quotes = not in_quotes
                    elif char == ',' and not in_quotes:
                        parts.append(current)
                        current = ""
                    else:
                        current += char
                parts.append(current)

                # 格式: 期号,日期,k01,k02,...,k20,...
                # k01-k20 在索引 2-21
                if len(parts) >= 22:
                    try:
                        numbers = [int(parts[i]) for i in range(2, 22)]
                        self.draws.append(numbers)
                    except ValueError:
                        continue

            print(f"Loaded {len(self.draws)} draws from {self.data_file}")
        except Exception as e:
            print(f"Error loading data: {e}")
            import traceback
            traceback.print_exc()
            self.draws = []

    def calculate_baseline(self, pick_count: int = 10) -> float:
        """
        计算随机选号的基线命中率

        快乐8: 从80个号码中抽20个，选pick_count个
        期望命中 = pick_count * 20 / 80 = pick_count * 0.25
        """
        return pick_count * 0.25

    def backtest_frequency_strategy(self, window: int = 10,
                                     pick_count: int = 10,
                                     test_size: int = 100) -> BacktestResult:
        """
        回测频率策略

        策略: 选择最近window期出现频率最高的号码
        """
        if len(self.draws) < window + test_size:
            return None

        hits_list = []
        hit_distribution = defaultdict(int)

        for i in range(window, min(len(self.draws), window + test_size)):
            # 使用前window期数据预测
            recent_draws = self.draws[i-window:i]
            freq_counter = Counter()
            for draw in recent_draws:
                freq_counter.update(draw)

            # 选择频率最高的号码
            top_nums = [num for num, _ in freq_counter.most_common(pick_count)]

            # 如果不够pick_count个，补充其他号码
            if len(top_nums) < pick_count:
                all_nums = set(range(1, 81))
                remaining = list(all_nums - set(top_nums))
                np.random.shuffle(remaining)
                top_nums.extend(remaining[:pick_count - len(top_nums)])

            # 计算命中数
            actual = set(self.draws[i])
            predicted = set(top_nums[:pick_count])
            hits = len(actual.intersection(predicted))

            hits_list.append(hits)
            hit_distribution[hits] += 1

        total_predictions = len(hits_list)
        total_hits = sum(hits_list)
        avg_hits = np.mean(hits_list)
        perfect_rate = hit_distribution.get(pick_count, 0) / total_predictions

        baseline = self.calculate_baseline(pick_count)
        improvement = (avg_hits - baseline) / baseline * 100

        return BacktestResult(
            strategy_name="Frequency Strategy",
            total_predictions=total_predictions,
            total_hits=total_hits,
            avg_hits_per_draw=avg_hits,
            perfect_hit_rate=perfect_rate,
            hit_distribution=dict(hit_distribution),
            baseline_avg=baseline,
            improvement=improvement
        )

    def backtest_overdue_strategy(self, pick_count: int = 10,
                                   test_size: int = 100) -> BacktestResult:
        """
        回测遗漏策略

        策略: 选择遗漏值最高的号码
        """
        if len(self.draws) < test_size + 10:
            return None

        hits_list = []
        hit_distribution = defaultdict(int)

        for i in range(10, min(len(self.draws), 10 + test_size)):
            # 计算当前遗漏值
            current_omission = {num: 0 for num in range(1, 81)}

            for j in range(i - 1, -1, -1):
                draw_set = set(self.draws[j])
                for num in range(1, 81):
                    if num in draw_set:
                        break
                    else:
                        current_omission[num] += 1

            # 对于已在第一期出现的号码，重新计算
            for num in range(1, 81):
                found = False
                for j in range(i - 1, -1, -1):
                    if num in self.draws[j]:
                        current_omission[num] = i - 1 - j
                        found = True
                        break
                if not found:
                    current_omission[num] = i

            # 选择遗漏值最高的号码
            sorted_nums = sorted(current_omission.items(),
                                key=lambda x: x[1], reverse=True)
            top_nums = [num for num, _ in sorted_nums[:pick_count]]

            # 计算命中数
            actual = set(self.draws[i])
            predicted = set(top_nums)
            hits = len(actual.intersection(predicted))

            hits_list.append(hits)
            hit_distribution[hits] += 1

        total_predictions = len(hits_list)
        total_hits = sum(hits_list)
        avg_hits = np.mean(hits_list)
        perfect_rate = hit_distribution.get(pick_count, 0) / total_predictions

        baseline = self.calculate_baseline(pick_count)
        improvement = (avg_hits - baseline) / baseline * 100

        return BacktestResult(
            strategy_name="Overdue Strategy",
            total_predictions=total_predictions,
            total_hits=total_hits,
            avg_hits_per_draw=avg_hits,
            perfect_hit_rate=perfect_rate,
            hit_distribution=dict(hit_distribution),
            baseline_avg=baseline,
            improvement=improvement
        )

    def backtest_zone_balanced_strategy(self, pick_count: int = 10,
                                         test_size: int = 100) -> BacktestResult:
        """
        回测区间平衡策略

        策略: 从每个区间均匀选择号码
        """
        if len(self.draws) < test_size + 10:
            return None

        hits_list = []
        hit_distribution = defaultdict(int)

        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        nums_per_zone = pick_count // 4
        extra = pick_count % 4

        for i in range(10, min(len(self.draws), 10 + test_size)):
            # 计算各区间的频率
            recent_draws = self.draws[max(0, i-10):i]
            zone_freq = {z: Counter() for z in range(4)}

            for draw in recent_draws:
                for num in draw:
                    zone_idx = (num - 1) // 20
                    zone_freq[zone_idx][num] += 1

            # 从每个区间选择最热的号码
            selected = []
            for z in range(4):
                n_to_pick = nums_per_zone + (1 if z < extra else 0)
                zone_start, zone_end = zones[z]

                if zone_freq[z]:
                    top = [num for num, _ in zone_freq[z].most_common(n_to_pick)]
                else:
                    top = list(range(zone_start, zone_start + n_to_pick))

                # 补充随机号码
                while len(top) < n_to_pick:
                    rand_num = np.random.randint(zone_start, zone_end + 1)
                    if rand_num not in top:
                        top.append(rand_num)

                selected.extend(top[:n_to_pick])

            # 计算命中数
            actual = set(self.draws[i])
            predicted = set(selected[:pick_count])
            hits = len(actual.intersection(predicted))

            hits_list.append(hits)
            hit_distribution[hits] += 1

        total_predictions = len(hits_list)
        total_hits = sum(hits_list)
        avg_hits = np.mean(hits_list)
        perfect_rate = hit_distribution.get(pick_count, 0) / total_predictions

        baseline = self.calculate_baseline(pick_count)
        improvement = (avg_hits - baseline) / baseline * 100

        return BacktestResult(
            strategy_name="Zone Balanced Strategy",
            total_predictions=total_predictions,
            total_hits=total_hits,
            avg_hits_per_draw=avg_hits,
            perfect_hit_rate=perfect_rate,
            hit_distribution=dict(hit_distribution),
            baseline_avg=baseline,
            improvement=improvement
        )

    def backtest_cold_hot_ratio_strategy(self, pick_count: int = 10,
                                          cold_ratio: float = 0.6,
                                          test_size: int = 100) -> BacktestResult:
        """
        回测冷热比例策略

        策略: 按3:2比例混合冷号和热号
        """
        if len(self.draws) < test_size + 20:
            return None

        hits_list = []
        hit_distribution = defaultdict(int)

        for i in range(20, min(len(self.draws), 20 + test_size)):
            # 计算遗漏值 (冷号标准)
            current_omission = {}
            for num in range(1, 81):
                omit = 0
                for j in range(i - 1, -1, -1):
                    if num in self.draws[j]:
                        omit = i - 1 - j
                        break
                    omit += 1
                current_omission[num] = omit

            # 计算近10期频率 (热号标准)
            freq_10 = Counter()
            for draw in self.draws[i-10:i]:
                freq_10.update(draw)

            # 分类冷热号
            cold_threshold = 10
            hot_threshold = 4

            cold_nums = [n for n in range(1, 81) if current_omission[n] >= cold_threshold]
            hot_nums = [n for n in range(1, 81) if freq_10.get(n, 0) >= hot_threshold]

            # 按遗漏值排序冷号，按频率排序热号
            cold_nums.sort(key=lambda x: current_omission[x], reverse=True)
            hot_nums.sort(key=lambda x: freq_10.get(x, 0), reverse=True)

            # 选择号码
            n_cold = int(pick_count * cold_ratio)
            n_hot = pick_count - n_cold

            selected = []
            selected.extend(cold_nums[:n_cold])
            selected.extend([n for n in hot_nums if n not in selected][:n_hot])

            # 补充随机号码
            while len(selected) < pick_count:
                rand_num = np.random.randint(1, 81)
                if rand_num not in selected:
                    selected.append(rand_num)

            # 计算命中数
            actual = set(self.draws[i])
            predicted = set(selected[:pick_count])
            hits = len(actual.intersection(predicted))

            hits_list.append(hits)
            hit_distribution[hits] += 1

        total_predictions = len(hits_list)
        total_hits = sum(hits_list)
        avg_hits = np.mean(hits_list)
        perfect_rate = hit_distribution.get(pick_count, 0) / total_predictions

        baseline = self.calculate_baseline(pick_count)
        improvement = (avg_hits - baseline) / baseline * 100

        return BacktestResult(
            strategy_name="Cold-Hot Ratio Strategy",
            total_predictions=total_predictions,
            total_hits=total_hits,
            avg_hits_per_draw=avg_hits,
            perfect_hit_rate=perfect_rate,
            hit_distribution=dict(hit_distribution),
            baseline_avg=baseline,
            improvement=improvement
        )

    def backtest_random_strategy(self, pick_count: int = 10,
                                  test_size: int = 100,
                                  n_trials: int = 10) -> BacktestResult:
        """
        回测随机策略 (作为基准)

        多次随机选号取平均
        """
        if len(self.draws) < test_size:
            return None

        all_hits = []

        for _ in range(n_trials):
            hits_list = []

            for i in range(test_size):
                selected = np.random.choice(range(1, 81), pick_count, replace=False)

                actual = set(self.draws[i])
                predicted = set(selected)
                hits = len(actual.intersection(predicted))
                hits_list.append(hits)

            all_hits.extend(hits_list)

        avg_hits = np.mean(all_hits)
        hit_distribution = Counter(all_hits)
        total_predictions = len(all_hits)
        perfect_rate = hit_distribution.get(pick_count, 0) / total_predictions

        baseline = self.calculate_baseline(pick_count)

        return BacktestResult(
            strategy_name="Random Strategy (Baseline)",
            total_predictions=total_predictions,
            total_hits=sum(all_hits),
            avg_hits_per_draw=avg_hits,
            perfect_hit_rate=perfect_rate,
            hit_distribution=dict(hit_distribution),
            baseline_avg=baseline,
            improvement=0.0
        )

    def run_full_backtest(self, pick_count: int = 10,
                          test_size: int = 100) -> List[BacktestResult]:
        """运行完整回测"""
        results = []

        print(f"\n{'='*60}")
        print(f"Running Backtest: pick_count={pick_count}, test_size={test_size}")
        print(f"{'='*60}")

        # 随机策略 (基准)
        random_result = self.backtest_random_strategy(pick_count, test_size)
        if random_result:
            results.append(random_result)

        # 频率策略
        freq_result = self.backtest_frequency_strategy(10, pick_count, test_size)
        if freq_result:
            results.append(freq_result)

        # 遗漏策略
        overdue_result = self.backtest_overdue_strategy(pick_count, test_size)
        if overdue_result:
            results.append(overdue_result)

        # 区间平衡策略
        zone_result = self.backtest_zone_balanced_strategy(pick_count, test_size)
        if zone_result:
            results.append(zone_result)

        # 冷热比例策略
        cold_hot_result = self.backtest_cold_hot_ratio_strategy(pick_count, test_size=test_size)
        if cold_hot_result:
            results.append(cold_hot_result)

        # 打印结果
        print(f"\n{'Strategy':<30} {'Avg Hits':<10} {'Perfect%':<10} {'Improve%':<10}")
        print("-" * 60)

        for r in results:
            print(f"{r.strategy_name:<30} {r.avg_hits_per_draw:<10.3f} "
                  f"{r.perfect_hit_rate*100:<10.2f} {r.improvement:<+10.2f}")

        print("-" * 60)
        print(f"Baseline (Random): {results[0].baseline_avg:.3f} avg hits expected")

        return results


def run_backtest():
    """运行回测主程序"""
    backtester = SimpleBacktester()

    if not backtester.draws:
        print("No data loaded. Exiting.")
        return

    # 测试选10
    results_10 = backtester.run_full_backtest(pick_count=10, test_size=100)

    # 测试选5
    results_5 = backtester.run_full_backtest(pick_count=5, test_size=100)

    # 测试选20
    results_20 = backtester.run_full_backtest(pick_count=20, test_size=100)

    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY")
    print("=" * 60)

    # 找出最佳策略
    best_improvement = max(r.improvement for r in results_10 if r.strategy_name != "Random Strategy (Baseline)")
    best_strategy = [r for r in results_10 if r.improvement == best_improvement][0]

    print(f"\nBest Strategy for Pick-10: {best_strategy.strategy_name}")
    print(f"  Average Hits: {best_strategy.avg_hits_per_draw:.3f}")
    print(f"  Improvement over random: {best_strategy.improvement:+.2f}%")

    return results_10, results_5, results_20


if __name__ == "__main__":
    run_backtest()
