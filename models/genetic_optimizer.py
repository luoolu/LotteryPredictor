"""
Genetic Algorithm Optimizer for KL8 Lottery
遗传算法优化器

Use evolutionary computation to find optimal number selections:
- Chromosome: 10 selected numbers
- Fitness: Historical backtest + coverage diversity
- Operators: Crossover, Mutation
- Selection: Tournament selection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import Counter
import random
import config


class GeneticOptimizer:
    """
    Genetic Algorithm based number selection optimizer
    Uses evolutionary approach to find optimal combinations
    """
    
    def __init__(self, 
                 population_size: int = 100,
                 n_generations: int = 50,
                 mutation_rate: float = 0.15,
                 crossover_rate: float = 0.8,
                 elite_size: int = 5,
                 tournament_size: int = 5):
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.tournament_size = tournament_size
        
        self.best_individual = None
        self.best_fitness = -float('inf')
        self.fitness_history = []
        
    def _create_individual(self, candidate_pool: List[int] = None) -> np.ndarray:
        """Create a random individual (10 numbers)"""
        if candidate_pool and len(candidate_pool) >= 10:
            return np.array(sorted(random.sample(candidate_pool, 10)))
        return np.array(sorted(random.sample(range(1, 81), 10)))
    
    def _create_population(self, candidate_pool: List[int] = None) -> List[np.ndarray]:
        """Create initial population"""
        return [self._create_individual(candidate_pool) for _ in range(self.population_size)]
    
    def _calculate_fitness(self, individual: np.ndarray, 
                           historical_draws: np.ndarray,
                           n_recent: int = 100) -> float:
        """
        Calculate fitness of an individual based on historical performance
        
        Fitness components:
        1. Historical hit rate (how well would this selection have done)
        2. Coverage diversity (zone, tail balance)
        3. Trend alignment (recent hot/cold patterns)
        """
        individual_set = set(individual)
        
        # 1. Historical hit rate (backtest on recent draws)
        recent_draws = historical_draws[-n_recent:]
        hit_counts = []
        for draw in recent_draws:
            hits = len(individual_set & set(draw))
            hit_counts.append(hits)
        
        avg_hits = np.mean(hit_counts)
        max_hits = max(hit_counts)
        
        # Heavy bonus for high hit counts
        hit_score = avg_hits * 2 + max_hits * 0.5
        
        # 2. Coverage diversity score
        zones = set((n - 1) // 10 for n in individual)
        tails = set(n % 10 for n in individual)
        odds = sum(1 for n in individual if n % 2 == 1)
        
        # Optimal: 5-6 zones, 6-8 tails, 5-6 odds
        zone_score = min(len(zones), 6) / 6  # More zones = better
        tail_score = min(len(tails), 8) / 8  # More tails = better
        odd_balance = 1 - abs(odds - 5) / 5  # 5 odds is optimal
        
        diversity_score = (zone_score + tail_score + odd_balance) / 3 * 2
        
        # 3. Trend alignment (recent frequency)
        recent_freq = Counter()
        for draw in recent_draws[-20:]:
            for num in draw:
                recent_freq[num] += 1
        
        trend_score = sum(recent_freq.get(n, 0) for n in individual) / (20 * 20) * 3
        
        # Combined fitness
        fitness = hit_score + diversity_score + trend_score
        
        return fitness
    
    def _tournament_select(self, population: List[np.ndarray], 
                           fitness_scores: List[float]) -> np.ndarray:
        """Select individual using tournament selection"""
        tournament_idx = random.sample(range(len(population)), self.tournament_size)
        tournament_fitness = [(idx, fitness_scores[idx]) for idx in tournament_idx]
        winner_idx = max(tournament_fitness, key=lambda x: x[1])[0]
        return population[winner_idx].copy()
    
    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single point crossover between two parents"""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        # Combine genes from both parents
        all_genes = list(set(parent1) | set(parent2))
        
        # Randomly split
        random.shuffle(all_genes)
        
        child1_genes = sorted(all_genes[:10])
        child2_genes = sorted(all_genes[10:20] if len(all_genes) >= 20 else all_genes[-10:])
        
        # Ensure exactly 10 unique numbers
        while len(child1_genes) < 10:
            new_gene = random.randint(1, 80)
            if new_gene not in child1_genes:
                child1_genes.append(new_gene)
                child1_genes.sort()
        
        while len(child2_genes) < 10:
            new_gene = random.randint(1, 80)
            if new_gene not in child2_genes:
                child2_genes.append(new_gene)
                child2_genes.sort()
        
        return np.array(child1_genes[:10]), np.array(child2_genes[:10])
    
    def _mutate(self, individual: np.ndarray, candidate_pool: List[int] = None) -> np.ndarray:
        """Mutate an individual by replacing some numbers"""
        mutated = individual.copy()
        
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                # Replace with a random number
                if candidate_pool:
                    new_num = random.choice(candidate_pool)
                else:
                    # Prefer neighbor numbers (±1, ±2)
                    if random.random() < 0.5:
                        offset = random.choice([-2, -1, 1, 2])
                        new_num = max(1, min(80, mutated[i] + offset))
                    else:
                        new_num = random.randint(1, 80)
                
                if new_num not in mutated:
                    mutated[i] = new_num
        
        return np.array(sorted(mutated))
    
    def optimize(self, historical_draws: np.ndarray,
                 candidate_pool: List[int] = None) -> Dict:
        """
        Run genetic algorithm optimization
        
        Args:
            historical_draws: Historical draw data
            candidate_pool: Optional pool of candidate numbers
            
        Returns:
            Best selection found and optimization stats
        """
        print("Running Genetic Algorithm optimization...")
        
        # Initialize population
        population = self._create_population(candidate_pool)
        
        for generation in range(self.n_generations):
            # Calculate fitness for all individuals
            fitness_scores = [
                self._calculate_fitness(ind, historical_draws)
                for ind in population
            ]
            
            # Track best
            gen_best_idx = np.argmax(fitness_scores)
            gen_best_fitness = fitness_scores[gen_best_idx]
            
            if gen_best_fitness > self.best_fitness:
                self.best_fitness = gen_best_fitness
                self.best_individual = population[gen_best_idx].copy()
            
            self.fitness_history.append({
                'generation': generation,
                'best_fitness': gen_best_fitness,
                'avg_fitness': np.mean(fitness_scores)
            })
            
            # Elitism: keep top individuals
            elite_idx = np.argsort(fitness_scores)[-self.elite_size:]
            new_population = [population[i].copy() for i in elite_idx]
            
            # Generate rest of population through selection and crossover
            while len(new_population) < self.population_size:
                # Select parents
                parent1 = self._tournament_select(population, fitness_scores)
                parent2 = self._tournament_select(population, fitness_scores)
                
                # Crossover
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutate
                child1 = self._mutate(child1, candidate_pool)
                child2 = self._mutate(child2, candidate_pool)
                
                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)
            
            population = new_population
        
        print(f"  Best fitness: {self.best_fitness:.3f}")
        print(f"  Best selection: {list(self.best_individual)}")
        
        return {
            'best_selection': list(self.best_individual),
            'best_fitness': self.best_fitness,
            'fitness_history': self.fitness_history,
            'final_population': [list(ind) for ind in population[:10]]
        }
    
    def get_recommendation(self, df: pd.DataFrame, 
                           candidate_pool: List[int] = None) -> Dict:
        """
        Get GA-optimized recommendation
        """
        historical_draws = df[config.NUMBER_COLUMNS].values
        
        result = self.optimize(historical_draws, candidate_pool)
        
        return {
            'ga_pick10': sorted(result['best_selection']),
            'fitness': result['best_fitness'],
            'alternative_picks': result['final_population'][:5]
        }


class DeltaSystemAnalyzer:
    """
    Delta System Analysis (差値分析)
    Analyzes gaps between consecutive drawn numbers
    """
    
    def __init__(self):
        self.delta_patterns = {}
        self.frequent_deltas = []
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze delta patterns in historical draws
        """
        all_numbers = df[config.NUMBER_COLUMNS].values
        
        # Calculate deltas for each draw
        all_deltas = []
        delta_counts = Counter()
        
        for draw in all_numbers:
            sorted_draw = sorted(draw)
            deltas = [sorted_draw[i+1] - sorted_draw[i] for i in range(len(sorted_draw)-1)]
            all_deltas.append(deltas)
            
            for d in deltas:
                delta_counts[d] += 1
        
        # Most frequent deltas
        self.frequent_deltas = delta_counts.most_common(10)
        
        # Recent delta trend
        recent_deltas = all_deltas[-30:]
        avg_deltas_per_position = []
        for pos in range(19):  # 19 gaps between 20 numbers
            pos_deltas = [d[pos] for d in recent_deltas]
            avg_deltas_per_position.append(np.mean(pos_deltas))
        
        # Predict likely deltas for next draw
        predicted_deltas = [round(d) for d in avg_deltas_per_position]
        
        # Generate candidate numbers based on delta pattern
        last_draw = sorted(all_numbers[-1])
        delta_candidates = set()
        
        for start in range(1, 81):
            candidate = [start]
            for delta in predicted_deltas[:9]:  # Generate 10 numbers
                next_num = candidate[-1] + max(1, delta)
                if next_num <= 80:
                    candidate.append(next_num)
                else:
                    break
            if len(candidate) >= 10:
                delta_candidates.update(candidate[:10])
        
        return {
            'frequent_deltas': self.frequent_deltas,
            'avg_deltas': avg_deltas_per_position,
            'predicted_deltas': predicted_deltas,
            'delta_candidates': sorted(list(delta_candidates))[:20],
            'last_draw_deltas': [last_draw[i+1] - last_draw[i] for i in range(len(last_draw)-1)]
        }


class PeriodicityAnalyzer:
    """
    Periodicity Detection (周期性检测)
    Detect cycles in number appearances
    """
    
    def __init__(self):
        self.number_periods = {}
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze periodicity patterns for each number
        """
        all_numbers = df[config.NUMBER_COLUMNS].values
        n_draws = len(all_numbers)
        
        # For each number, find gaps between appearances
        number_gaps = {num: [] for num in range(1, 81)}
        number_last_seen = {num: -1 for num in range(1, 81)}
        
        for i, draw in enumerate(all_numbers):
            for num in draw:
                if number_last_seen[num] >= 0:
                    gap = i - number_last_seen[num]
                    number_gaps[num].append(gap)
                number_last_seen[num] = i
        
        # Calculate periodicity metrics for each number
        periodic_numbers = []
        
        for num in range(1, 81):
            gaps = number_gaps[num]
            if len(gaps) < 5:
                continue
            
            avg_gap = np.mean(gaps)
            std_gap = np.std(gaps)
            
            # Coefficient of variation (lower = more periodic)
            cv = std_gap / avg_gap if avg_gap > 0 else float('inf')
            
            # Current gap
            current_gap = n_draws - 1 - number_last_seen[num]
            
            # Is it due? (current gap >= average gap)
            is_due = current_gap >= avg_gap * 0.9
            
            self.number_periods[num] = {
                'avg_period': avg_gap,
                'std_period': std_gap,
                'cv': cv,
                'current_gap': current_gap,
                'is_due': is_due,
                'periodicity_score': 1 / (1 + cv) if cv < float('inf') else 0
            }
            
            if cv < 0.5 and is_due:  # Relatively periodic and due
                periodic_numbers.append((num, self.number_periods[num]))
        
        # Sort by periodicity score
        periodic_numbers.sort(key=lambda x: -x[1]['periodicity_score'])
        
        # Get due numbers based on period analysis
        due_numbers = [
            num for num in range(1, 81)
            if num in self.number_periods and self.number_periods[num]['is_due']
        ]
        
        return {
            'number_periods': self.number_periods,
            'most_periodic': periodic_numbers[:15],
            'due_by_period': sorted(due_numbers)[:20],
            'cycle_recommendations': [num for num, _ in periodic_numbers[:10]]
        }


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Genetic Algorithm & Pattern Analysis Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    # Test GA
    print("--- Genetic Algorithm ---")
    ga = GeneticOptimizer(population_size=50, n_generations=30)
    ga_result = ga.get_recommendation(processor.df)
    print(f"GA Pick 10: {ga_result['ga_pick10']}")
    print(f"Fitness: {ga_result['fitness']:.3f}")
    
    # Test Delta System
    print("\n--- Delta System ---")
    delta = DeltaSystemAnalyzer()
    delta_result = delta.analyze(processor.df)
    print(f"Frequent deltas: {delta_result['frequent_deltas'][:5]}")
    print(f"Delta candidates: {delta_result['delta_candidates'][:10]}")
    
    # Test Periodicity
    print("\n--- Periodicity Analysis ---")
    period = PeriodicityAnalyzer()
    period_result = period.analyze(processor.df)
    print(f"Due by period: {period_result['due_by_period'][:10]}")
    print(f"Most periodic numbers: {[n for n, _ in period_result['most_periodic'][:5]]}")
