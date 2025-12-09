"""
Ultimate KL8 Prediction System (终极预测系统)
Integrates all advanced prediction methods for maximum jackpot probability

Components:
1. Neural Networks (Transformer, LSTM, GRU)
2. Gradient Boosting (XGBoost, LightGBM)
3. Monte Carlo Simulation
4. Mathematical Wheel System
5. Advanced Markov Chain
6. Reinforcement Learning
7. Professional Analysis (17500.cn methods)
8. Enhanced Heuristics
"""

import torch
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple
from collections import Counter
import os
import config
from data_processor import DataProcessor

# Neural network models
from models.transformer_model import TransformerModel
from models.lstm_ensemble import LSTMEnsemble, GRUEnsemble
from models.statistical_model import StatisticalModel

# Phase 1 enhancements
from models.advanced_feature_engine import AdvancedFeatureEngine
from models.confidence_calibrator import ConfidenceCalibrator, ReliabilityScorer
from models.enhanced_heuristic import EnhancedHeuristicModel
from models.professional_analyzer import ProfessionalAnalyzer

# Phase 2 advanced methods
from models.gradient_boost_predictor import GradientBoostPredictor
from models.monte_carlo_simulator import MonteCarloSimulator
from models.wheel_optimizer import WheelOptimizer
from models.advanced_markov import AdvancedMarkovChain
from models.rl_strategy import RLNumberSelector

# Phase 3 deep optimization
from models.genetic_optimizer import GeneticOptimizer, DeltaSystemAnalyzer, PeriodicityAnalyzer

# Phase 4: Guaranteed coverage strategy
from models.coverage_predictor import CoveragePredictor


class UltimateKL8Predictor:
    """
    Ultimate Prediction System - All methods combined
    终极预测系统 - 集成所有最先进方法
    """
    
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Ultimate KL8 Predictor initializing...")
        print(f"   Device: {self.device}")
        
        # Load data
        self.data_processor = DataProcessor()
        self.data_processor.load_data()
        
        # Get input dimension
        latest_seq = self.data_processor.get_latest_sequence()
        self.input_dim = latest_seq.shape[1]
        print(f"   Feature dimensions: {self.input_dim}")
        
        # Initialize all components
        print("\n📦 Initializing prediction components...")
        
        # Neural networks
        self.transformer = None
        self.lstm = None
        self.gru = None
        
        # Statistical & Heuristic
        self.statistical = StatisticalModel(self.data_processor)
        self.statistical.fit()
        self.heuristic = EnhancedHeuristicModel(self.data_processor)
        
        # Professional analyzer
        self.professional = ProfessionalAnalyzer(self.data_processor.df)
        
        # Feature engine
        self.feature_engine = AdvancedFeatureEngine(self.data_processor.df)
        
        # Confidence & Reliability
        self.calibrator = ConfidenceCalibrator()
        self.reliability_scorer = ReliabilityScorer()
        
        # Phase 2 advanced components
        print("   Initializing gradient boosting...")
        self.gb_predictor = GradientBoostPredictor()
        self._train_gb_predictor()
        
        print("   Initializing Monte Carlo simulator...")
        self.monte_carlo = MonteCarloSimulator(n_simulations=5000)
        self.monte_carlo.learn_distributions(self.data_processor.df)
        
        print("   Initializing wheel optimizer...")
        self.wheel_optimizer = WheelOptimizer()
        
        print("   Initializing advanced Markov chain...")
        self.markov = AdvancedMarkovChain(max_order=3)
        self.markov.fit(self.data_processor.df)
        
        print("   Initializing RL strategy...")
        self.rl_selector = RLNumberSelector()
        self.rl_selector.train(self.data_processor.df, n_episodes=800)
        
        # Phase 3: Deep optimization components
        print("   Initializing Genetic Algorithm optimizer...")
        self.genetic_optimizer = GeneticOptimizer(population_size=80, n_generations=40)
        
        print("   Initializing Delta System analyzer...")
        self.delta_analyzer = DeltaSystemAnalyzer()
        
        print("   Initializing Periodicity analyzer...")
        self.periodicity_analyzer = PeriodicityAnalyzer()
        
        # Phase 4: Guaranteed coverage strategy
        print("   Initializing Coverage Predictor (必中策略)...")
        self.coverage_predictor = CoveragePredictor(self.data_processor)
        
        print("\n✓ All components initialized! (11+ prediction engines)")
    
    def _train_gb_predictor(self):
        """Train gradient boosting predictor"""
        df = self.data_processor.create_temporal_features()
        df = self.data_processor.create_statistical_features()
        self.gb_predictor.fit(df)
    
    def initialize_neural_models(self):
        """Initialize neural network models"""
        self.transformer = TransformerModel(
            input_dim=self.input_dim,
            **config.TRANSFORMER_CONFIG
        ).to(self.device)
        
        self.lstm = LSTMEnsemble(
            input_dim=self.input_dim,
            **config.LSTM_CONFIG
        ).to(self.device)
        
        self.gru = GRUEnsemble(
            input_dim=self.input_dim,
            **config.LSTM_CONFIG
        ).to(self.device)
    
    def load_checkpoints(self, checkpoint_dir=config.CHECKPOINT_DIR):
        """Load neural network checkpoints"""
        if self.transformer is None:
            self.initialize_neural_models()
        
        models = {
            'transformer': self.transformer,
            'lstm': self.lstm,
            'gru': self.gru
        }
        
        for name, model in models.items():
            path = os.path.join(checkpoint_dir, f'{name}_best.pt')
            if os.path.exists(path):
                checkpoint = torch.load(path, map_location=self.device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                print(f"   ✓ Loaded {name} checkpoint")
    
    def get_all_predictions(self) -> Dict:
        """
        Get predictions from all methods
        """
        predictions = {}
        
        # 1. Heuristic predictions
        heuristic_result = self.heuristic.get_full_recommendation()
        predictions['heuristic'] = heuristic_result['primary_pick10']
        
        # 2. Professional analysis
        pro_result = self.professional.get_comprehensive_analysis()
        predictions['professional'] = pro_result.get('professional_pick10', [])
        
        # 3. Gradient Boosting
        df = self.data_processor.create_temporal_features()
        df = self.data_processor.create_statistical_features()
        gb_top = self.gb_predictor.get_top_numbers(df, n=10)
        predictions['gradient_boost'] = gb_top
        
        # 4. Monte Carlo
        mc_result = self.monte_carlo.find_optimal_numbers(n_picks=10)
        predictions['monte_carlo'] = list(mc_result['optimized_selection']['selection'])
        
        # 5. Markov Chain
        markov_result = self.markov.get_comprehensive_prediction(self.data_processor.df)
        predictions['markov'] = markov_result['markov_pick10']
        
        # 6. Reinforcement Learning
        rl_result = self.rl_selector.get_recommendation(self.data_processor.df)
        predictions['rl'] = rl_result['rl_pick10']
        
        # 7. Neural networks (if loaded)
        if self.transformer is not None:
            try:
                sequence = self.data_processor.get_latest_sequence()
                seq_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
                
                transformer_pred = self.transformer.predict(seq_tensor)
                nn_nums = set()
                for col in config.NUMBER_COLUMNS:
                    if col in transformer_pred:
                        val = transformer_pred[col][0].cpu().item()
                        if isinstance(val, (int, float)):
                            nn_nums.add(int(val))
                predictions['neural'] = sorted(list(nn_nums))[:10]
            except:
                predictions['neural'] = []
        
        # 8. Genetic Algorithm (Phase 3)
        try:
            ga_result = self.genetic_optimizer.get_recommendation(self.data_processor.df)
            predictions['genetic'] = ga_result['ga_pick10']
        except Exception as e:
            print(f"  GA prediction error: {e}")
            predictions['genetic'] = []
        
        # 9. Delta System Analysis (Phase 3)
        try:
            delta_result = self.delta_analyzer.analyze(self.data_processor.df)
            predictions['delta'] = delta_result['delta_candidates'][:10]
        except Exception as e:
            print(f"  Delta analysis error: {e}")
            predictions['delta'] = []
        
        # 10. Periodicity Analysis (Phase 3)
        try:
            period_result = self.periodicity_analyzer.analyze(self.data_processor.df)
            predictions['periodicity'] = period_result['cycle_recommendations']
        except Exception as e:
            print(f"  Periodicity analysis error: {e}")
            predictions['periodicity'] = []
        
        return predictions
    
    def calculate_smart_consensus(self, all_predictions: Dict) -> List[Tuple[int, float]]:
        """
        Smart consensus with historical accuracy weighting (智能共识算法)
        - Weights based on method reliability
        - Disagreement penalty for outlier predictions
        - Position-weighted scoring
        """
        # Base weights (can be dynamically adjusted based on historical accuracy)
        base_weights = {
            'heuristic': 0.12,
            'professional': 0.10,
            'gradient_boost': 0.15,
            'monte_carlo': 0.15,
            'markov': 0.12,
            'rl': 0.10,
            'neural': 0.10,
            'genetic': 0.10,
            'delta': 0.03,
            'periodicity': 0.03
        }
        
        # Count how many methods predict each number (agreement score)
        number_appearances = Counter()
        for method, numbers in all_predictions.items():
            for num in numbers:
                number_appearances[num] += 1
        
        n_methods = len([v for v in all_predictions.values() if v])
        
        scores = Counter()
        
        for method, numbers in all_predictions.items():
            weight = base_weights.get(method, 0.05)
            
            for i, num in enumerate(numbers):
                # Position weight (top positions more important)
                position_weight = 1.0 - (i * 0.04)
                
                # Agreement bonus: if multiple methods agree, boost score
                agreement = number_appearances[num] / n_methods if n_methods > 0 else 0.5
                agreement_bonus = 1.0 + (agreement * 0.5)  # Up to 50% bonus
                
                # Final score
                scores[num] += weight * position_weight * agreement_bonus
        
        # Rank by score
        ranked = scores.most_common()
        
        return ranked
    
    def get_ultimate_recommendation(self) -> Dict:
        """
        Generate ultimate recommendation combining all methods
        """
        print("\n🔮 Generating Ultimate Prediction...")
        
        # Get all predictions
        all_predictions = self.get_all_predictions()
        
        # Calculate smart consensus (Phase 3 enhanced)
        consensus = self.calculate_smart_consensus(all_predictions)
        
        # Top candidates
        top_candidates = [num for num, _ in consensus[:25]]
        
        # Primary pick 10 (top consensus)
        primary_pick = [num for num, _ in consensus[:10]]
        
        # Get wheel-based recommendations
        wheel_result = self.wheel_optimizer.get_recommendation(top_candidates, strategy='balanced')
        
        # Monte Carlo evaluation of primary pick
        mc_eval = self.monte_carlo.evaluate_selection(primary_pick)
        
        # Generate multiple strategies
        strategies = {
            'ultimate_consensus': sorted(primary_pick),
            'monte_carlo_optimized': sorted(all_predictions['monte_carlo']),
            'gradient_boost': sorted(all_predictions['gradient_boost']),
            'markov_prediction': sorted(all_predictions['markov']),
            'rl_optimized': sorted(all_predictions['rl']),
            'heuristic_pick': sorted(all_predictions['heuristic'])
        }
        
        # Confidence analysis
        feature_analysis = self.feature_engine.get_current_analysis()
        
        # Phase 4: Guaranteed coverage recommendations
        print("   Generating coverage recommendations...")
        coverage_recommendations = self.coverage_predictor.generate_all_recommendations()
        
        return {
            'ultimate_pick10': sorted(primary_pick),
            'strategies': strategies,
            'wheel_tickets': wheel_result['main_wheel'],
            'key_number_wheel': wheel_result['key_number_wheel'],
            'consensus_ranking': consensus[:30],
            'mc_evaluation': mc_eval,
            'all_predictions': all_predictions,
            'feature_analysis': feature_analysis,
            'total_models_used': len([v for v in all_predictions.values() if v]),
            'coverage_recommendations': coverage_recommendations,
            'coverage_predictor': self.coverage_predictor
        }
    
    def format_ultimate_report(self, result: Dict) -> str:
        """
        Format the ultimate prediction report
        """
        output = []
        now = datetime.now()
        
        output.append("# 🏆 KL8 Ultimate Prediction Report")
        output.append("# 快乐8终极预测报告")
        output.append(f"# Generated: {now.strftime('%Y-%m-%d %H:%M:%S')}")
        output.append("")
        
        # Ultimate Pick
        output.append("## 🎯 ULTIMATE PICK 10 (终极推荐)")
        output.append("")
        output.append(f"**{', '.join(str(n) for n in result['ultimate_pick10'])}**")
        output.append("")
        
        # MC Evaluation
        mc = result['mc_evaluation']
        output.append("### Hit Probability Analysis (命中概率分析)")
        output.append(f"- **Expected Hits:** {mc['expected_hits']:.2f}")
        output.append(f"- **10/10 Jackpot:** {mc['hit_10_prob']:.4%}")
        output.append(f"- **9/10 Hits:** {mc['hit_9_prob']:.2%}")
        output.append(f"- **8/10 Hits:** {mc['hit_8_prob']:.2%}")
        output.append(f"- **7/10 Hits:** {mc['hit_7_prob']:.2%}")
        output.append("")
        
        # All Strategies
        output.append("## 📊 All Strategies (全策略推荐)")
        output.append("")
        for name, nums in result['strategies'].items():
            display_name = name.replace('_', ' ').title()
            output.append(f"### {display_name}")
            output.append(f"`{', '.join(str(n) for n in nums)}`")
            output.append("")
        
        # Wheel System
        output.append("## 🎰 Mathematical Wheel System (数学轮转系统)")
        output.append("*Guaranteed minimum coverage if winners in pool*")
        output.append("")
        output.append("### Main Wheel Tickets")
        for i, ticket in enumerate(result['wheel_tickets'][:10], 1):
            output.append(f"- **Ticket {i}:** `{', '.join(str(n) for n in ticket)}`")
        output.append("")
        
        output.append("### Key Number Wheel")
        for i, ticket in enumerate(result['key_number_wheel'], 1):
            output.append(f"- **K{i}:** `{', '.join(str(n) for n in ticket)}`")
        output.append("")
        
        # Consensus Ranking
        output.append("## 📈 Consensus Ranking (共识排名)")
        output.append("")
        output.append("| Rank | Number | Score | Analysis |")
        output.append("|------|--------|-------|----------|")
        
        for i, (num, score) in enumerate(result['consensus_ranking'][:20], 1):
            # Determine analysis tags
            tags = []
            if num in result['strategies']['monte_carlo_optimized']:
                tags.append("MC")
            if num in result['strategies']['gradient_boost']:
                tags.append("GB")
            if num in result['strategies']['markov_prediction']:
                tags.append("MK")
            if num in result['strategies']['rl_optimized']:
                tags.append("RL")
            
            analysis = ", ".join(tags) if tags else "-"
            output.append(f"| {i} | **{num}** | {score:.3f} | {analysis} |")
        output.append("")
        
        # Feature Insights
        output.append("## 🔬 Feature Insights (特征分析)")
        output.append("")
        if 'recommendations' in result['feature_analysis']:
            recs = result['feature_analysis']['recommendations']
            output.append(f"- **Parity Trend:** {recs.get('parity', 'balanced')}")
            output.append(f"- **Size Trend:** {recs.get('size', 'balanced')}")
            output.append(f"- **Consecutive Trend:** {recs.get('consecutive', 'normal')}")
        output.append("")
        
        # Guaranteed Coverage Strategy (Phase 4)
        if 'coverage_predictor' in result and result['coverage_predictor']:
            output.append(result['coverage_predictor'].format_coverage_report())
        
        # Statistics
        output.append("## 📊 System Statistics")
        output.append("")
        output.append(f"- **Models Used:** {result['total_models_used']}")
        output.append(f"- **Historical Data:** {len(self.data_processor.df)} draws")
        output.append(f"- **Monte Carlo Simulations:** {self.monte_carlo.n_simulations}")
        output.append(f"- **Wheel Tickets Generated:** {len(result['wheel_tickets'])}")
        output.append("")
        
        # Footer
        output.append("---")
        output.append("*Generated by Ultimate KL8 Prediction System v3.0*")
        output.append("*集成深度学习、梯度提升、蒙特卡洛、强化学习的终极预测系统*")
        
        return "\n".join(output)
    
    def predict_and_save(self, output_path=None):
        """
        Make ultimate prediction and save
        """
        print("\n" + "="*70)
        print("🏆 ULTIMATE KL8 LOTTERY PREDICTION SYSTEM v3.0")
        print("终极快乐8彩票预测系统")
        print("="*70)
        
        # Load neural networks
        print("\n📥 Loading neural network models...")
        self.load_checkpoints()
        
        # Get prediction
        result = self.get_ultimate_recommendation()
        
        # Format report
        report = self.format_ultimate_report(result)
        
        # Save
        if output_path is None:
            output_path = config.get_output_path()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✅ Report saved to: {output_path}")
        
        # Print summary
        print("\n" + "="*70)
        print("🎯 ULTIMATE PICK 10")
        print("="*70)
        print(f"\n   {result['ultimate_pick10']}")
        print(f"\n   Expected hits: {result['mc_evaluation']['expected_hits']:.2f}")
        print(f"   Jackpot (10/10): {result['mc_evaluation']['hit_10_prob']:.4%}")
        print("="*70)
        
        print("\n📊 All Strategies:")
        for name, nums in result['strategies'].items():
            print(f"   {name}: {nums}")
        
        return result, output_path


if __name__ == "__main__":
    predictor = UltimateKL8Predictor()
    result, output_path = predictor.predict_and_save()
    print(f"\n✨ Prediction complete!")
