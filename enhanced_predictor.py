"""
Enhanced KL8 Prediction System (优化版预测系统)
Comprehensive multi-model ensemble with advanced feature engineering,
dynamic weight adjustment, and pattern-based analysis.
Integrates professional analysis methods from 17500.cn community.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Tuple, List
import config
from data_processor import DataProcessor
from models.transformer_model import TransformerModel
from models.lstm_ensemble import LSTMEnsemble, GRUEnsemble
from models.statistical_model import StatisticalModel
from models.advanced_feature_engine import AdvancedFeatureEngine
from models.confidence_calibrator import ConfidenceCalibrator, ReliabilityScorer
from models.enhanced_heuristic import EnhancedHeuristicModel
from models.professional_analyzer import ProfessionalAnalyzer
import os


class EnhancedKL8Predictor:
    """
    Enhanced KL8 Prediction System
    优化版快乐8预测系统
    
    Features:
    - Multi-model ensemble with dynamic weights
    - Advanced feature engineering
    - Confidence calibration
    - Pattern-based analysis
    - Multiple prediction strategies
    """
    
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize data processor
        self.data_processor = DataProcessor()
        self.data_processor.load_data()
        
        # Initialize advanced feature engine
        self.feature_engine = AdvancedFeatureEngine(self.data_processor.df)
        
        # Calculate input dimension
        latest_seq = self.data_processor.get_latest_sequence()
        self.input_dim = latest_seq.shape[1]
        print(f"Input dimension: {self.input_dim}")
        
        # Initialize neural network models
        self.transformer = None
        self.lstm = None
        self.gru = None
        
        # Initialize statistical model
        self.statistical = StatisticalModel(self.data_processor)
        self.statistical.fit()
        
        # Initialize enhanced heuristic model
        self.heuristic = EnhancedHeuristicModel(self.data_processor)
        
        # Initialize confidence calibrator
        self.calibrator = ConfidenceCalibrator(
            temperature=1.5,
            lookback_period=config.DYNAMIC_WEIGHT_CONFIG['lookback_period']
        )
        
        # Initialize reliability scorer
        self.reliability_scorer = ReliabilityScorer()
        
        # Initialize professional analyzer (17500.cn methods)
        self.professional = ProfessionalAnalyzer(self.data_processor.df)
        
        # Dynamic weights (will be updated based on performance)
        self.dynamic_weights = {
            'transformer': 0.25,
            'lstm': 0.22,
            'gru': 0.18,
            'statistical': 0.15,
            'heuristic': 0.12,
            'professional': 0.08
        }
    
    def initialize_models(self):
        """Initialize all neural network models"""
        print("\nInitializing neural network models...")
        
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
        
        print("Models initialized successfully")
    
    def load_checkpoints(self, checkpoint_dir=config.CHECKPOINT_DIR):
        """Load trained model checkpoints"""
        if self.transformer is None:
            self.initialize_models()
        
        models = {
            'transformer': self.transformer,
            'lstm': self.lstm,
            'gru': self.gru
        }
        
        for name, model in models.items():
            checkpoint_path = os.path.join(checkpoint_dir, f'{name}_best.pt')
            if os.path.exists(checkpoint_path):
                print(f"Loading {name} checkpoint...")
                checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                print(f"  {name} loaded (epoch {checkpoint.get('epoch', 'unknown')})")
            else:
                print(f"  Warning: No checkpoint found for {name}")
    
    def predict_with_models(self, sequence: np.ndarray) -> Dict[str, Dict]:
        """Get predictions from all models"""
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        all_predictions = {}
        
        # Statistical model prediction
        stat_pred = self.statistical.predict()
        all_predictions['statistical'] = stat_pred
        
        # Neural network predictions
        if self.transformer is not None:
            try:
                transformer_pred = self.transformer.predict(sequence_tensor)
                all_predictions['transformer'] = {
                    k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                    for k, v in transformer_pred.items()
                }
            except Exception as e:
                print(f"  Transformer prediction error: {e}")
        
        if self.lstm is not None:
            try:
                lstm_pred = self.lstm.predict(sequence_tensor)
                all_predictions['lstm'] = {
                    k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                    for k, v in lstm_pred.items()
                }
            except Exception as e:
                print(f"  LSTM prediction error: {e}")
        
        if self.gru is not None:
            try:
                gru_pred = self.gru.predict(sequence_tensor)
                all_predictions['gru'] = {
                    k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                    for k, v in gru_pred.items()
                }
            except Exception as e:
                print(f"  GRU prediction error: {e}")
        
        return all_predictions
    
    def ensemble_predict(self, sequence: np.ndarray) -> Dict[str, int]:
        """Make ensemble prediction with dynamic weights"""
        all_predictions = self.predict_with_models(sequence)
        
        ensemble_pred = {}
        
        for col in config.NUMBER_COLUMNS:
            votes = []
            weights = []
            
            for model_name, predictions in all_predictions.items():
                if col in predictions:
                    pred_value = predictions[col]
                    if isinstance(pred_value, (int, float, np.integer, np.floating)):
                        votes.append(int(pred_value))
                        weight = self.dynamic_weights.get(model_name, 0.1)
                        weights.append(weight)
            
            if votes:
                min_val, max_val = config.NUMBER_RANGES[col]
                vote_dist = np.zeros(max_val - min_val + 1)
                
                for vote, weight in zip(votes, weights):
                    if min_val <= vote <= max_val:
                        vote_dist[vote - min_val] += weight
                
                if vote_dist.sum() > 0:
                    vote_dist /= vote_dist.sum()
                    ensemble_pred[col] = np.argmax(vote_dist) + min_val
                else:
                    ensemble_pred[col] = votes[0]
            else:
                ensemble_pred[col] = all_predictions['statistical'][col]
        
        return ensemble_pred
    
    def get_comprehensive_prediction(self) -> Dict:
        """
        Generate comprehensive prediction with all analysis
        综合预测，包含所有分析维度
        """
        # Get sequence
        latest_sequence = self.data_processor.get_latest_sequence()
        
        # Get model predictions
        all_predictions = self.predict_with_models(latest_sequence)
        ensemble_pred = self.ensemble_predict(latest_sequence)
        
        # Get enhanced heuristic recommendation
        heuristic_result = self.heuristic.get_full_recommendation(all_predictions)
        
        # Get feature analysis
        feature_analysis = self.feature_engine.get_current_analysis()
        
        # Get confidence data
        confidence_data = self.calibrator.get_overall_confidence(all_predictions)
        
        # Get reliability score
        reliability = self.reliability_scorer.calculate_reliability_score(
            confidence_data, feature_analysis
        )
        
        # Get professional analysis (17500.cn methods)
        professional_analysis = self.professional.get_comprehensive_analysis()
        
        return {
            'ensemble_prediction': ensemble_pred,
            'all_predictions': all_predictions,
            'heuristic': heuristic_result,
            'feature_analysis': feature_analysis,
            'confidence': confidence_data,
            'reliability': reliability,
            'professional': professional_analysis,
            'dynamic_weights': self.dynamic_weights
        }
    
    def format_enhanced_report(self, result: Dict) -> str:
        """
        Format comprehensive prediction report
        格式化综合预测报告
        """
        output = []
        now = datetime.now()
        
        # Header
        output.append("# KL8 Lottery Enhanced Prediction Report")
        output.append(f"# 快乐8彩票增强预测报告")
        output.append(f"# Prediction Date: {now.strftime('%Y-%m-%d %H:%M:%S')}")
        output.append("")
        
        # Section 1: Primary Recommendation
        output.append("## 🏆 Primary Recommendation (主要推荐)")
        output.append("")
        primary_nums = result['heuristic']['primary_pick10']
        output.append(f"**Pick 10 选十推荐:** `{', '.join(str(n) for n in primary_nums)}`")
        output.append("")
        
        # Reliability indicator
        reliability = result['reliability']
        level_emoji = {'RELIABLE': '🟢', 'MODERATE': '🟡', 'LOW': '🟠', 'UNRELIABLE': '🔴'}
        emoji = level_emoji.get(reliability['level'], '⚪')
        output.append(f"**Reliability (可信度):** {emoji} {reliability['level']} ({reliability['total_score']:.2f})")
        output.append(f"> {reliability['description']}")
        output.append("")
        
        # Section 2: Multiple Strategies
        output.append("## 📊 Multiple Strategies (多策略推荐)")
        output.append("")
        
        for strategy_key, strategy in result['heuristic']['strategies'].items():
            output.append(f"### {strategy['name']}")
            output.append(f"*{strategy['description']}*")
            output.append(f"`{', '.join(str(n) for n in strategy['numbers'])}`")
            output.append("")
        
        # Section 3: Rotation Matrix
        output.append("## 🔄 Rotation Matrix (轮转矩阵)")
        output.append("*Optimized combinations for multi-ticket strategy*")
        output.append("")
        
        for i, combo in enumerate(result['heuristic']['rotation_matrix'], 1):
            output.append(f"- **Set {i}:** `{', '.join(str(n) for n in combo)}`")
        output.append("")
        
        # Section 4: Model Predictions
        output.append("## 🤖 Model Predictions (模型预测)")
        output.append("")
        
        # Header row
        header = "Model," + ",".join([f"k{i:02d}" for i in range(1, 21)])
        output.append("```csv")
        output.append(header)
        
        # Ensemble prediction row
        ensemble = result['ensemble_prediction']
        ensemble_values = [str(ensemble.get(f'k{i:02d}', '-')) for i in range(1, 21)]
        output.append("Ensemble," + ",".join(ensemble_values))
        
        # Individual models
        for model_name in ['transformer', 'lstm', 'gru', 'statistical']:
            if model_name in result['all_predictions']:
                preds = result['all_predictions'][model_name]
                pred_values = []
                for i in range(1, 21):
                    col = f'k{i:02d}'
                    val = preds.get(col, '-')
                    if isinstance(val, (int, float, np.integer, np.floating)):
                        pred_values.append(str(int(val)))
                    else:
                        pred_values.append('-')
                output.append(f"{model_name.capitalize()}," + ",".join(pred_values))
        
        output.append("```")
        output.append("")
        
        # Section 5: Top Scoring Numbers
        output.append("## 🎯 Top Scoring Numbers (高分号码分析)")
        output.append("")
        output.append("| Rank | Number | Score | Omission | Heat | Analysis |")
        output.append("|------|--------|-------|----------|------|----------|")
        
        for i, score in enumerate(result['heuristic']['top_scores'][:15], 1):
            num = score['number']
            total = score['total_score']
            omission = score['omission']
            heat = score['heat']
            
            # Analysis tags
            tags = []
            if omission > score['avg_omission']:
                tags.append("Due")
            if heat > 0.5:
                tags.append("Hot")
            elif heat < -0.3:
                tags.append("Cold")
            if num in self.heuristic.PRIMES:
                tags.append("Prime")
                
            analysis = ", ".join(tags) if tags else "Normal"
            
            output.append(f"| {i} | **{num}** | {total:.3f} | {omission} | {heat:+.2f} | {analysis} |")
        
        output.append("")
        
        # Section 6: Current State Analysis
        output.append("## 📈 Current State Analysis (当前状态分析)")
        output.append("")
        
        state = result['heuristic']['state_analysis']
        
        # Zone Analysis
        output.append("### Zone Distribution (区间分布)")
        zone_status = state['zone_status']
        output.append(f"- **Hot Zones (热区):** {zone_status['hot_zones'] or 'None'}")
        output.append(f"- **Cold Zones (冷区):** {zone_status['cold_zones'] or 'None'}")
        output.append(f"- **Due Zone (待出区):** Zone {zone_status['due_zone']}")
        output.append(f"- **Balance Score:** {zone_status['balance_score']:.2f}")
        output.append("")
        
        # Tail Analysis
        output.append("### Tail Analysis (尾数分析)")
        tail_status = state['tail_status']
        output.append(f"- **Hot Tails (热尾):** {tail_status['hot_tails'] or 'None'}")
        output.append(f"- **Cold Tails (冷尾):** {tail_status['cold_tails'] or 'None'}")
        output.append("")
        
        # Consecutive Analysis
        output.append("### Consecutive Numbers (连号分析)")
        consec = state['consecutive_status']
        output.append(f"- **Recent Average:** {consec['average']:.1f} consecutive pairs")
        output.append(f"- **Last Draw:** {consec['last_count']} consecutive pairs")
        output.append(f"- **Trend:** Expect {consec['trend']} consecutive numbers")
        output.append("")
        
        # Feature Recommendations
        output.append("### Feature Recommendations (特征建议)")
        if 'recommendations' in result['feature_analysis']:
            recs = result['feature_analysis']['recommendations']
            output.append(f"- **Parity (奇偶):** {recs.get('parity', 'balanced')}")
            output.append(f"- **Size (大小):** {recs.get('size', 'balanced')}")
            output.append(f"- **Consecutive:** {recs.get('consecutive', 'normal')}")
        output.append("")
        
        # Section 7: Professional Analysis (17500.cn methods)
        output.append("## 🎲 Professional Analysis (专业分析方法)")
        output.append("*Based on 17500.cn community methods*")
        output.append("")
        
        if 'professional' in result:
            pro = result['professional']
            
            # 012路分析
            output.append("### 012路分析 (Remainder by 3)")
            if 'remainder_by_3' in pro:
                r3 = pro['remainder_by_3']
                output.append(f"- **0路 (÷3余0):** {r3['ratios'].get(0, 0):.1%}")
                output.append(f"- **1路 (÷3余1):** {r3['ratios'].get(1, 0):.1%}")
                output.append(f"- **2路 (÷3余2):** {r3['ratios'].get(2, 0):.1%}")
                output.append(f"- **Hot Path:** {r3.get('hot_path', '-')}路, **Cold Path:** {r3.get('cold_path', '-')}路")
                output.append(f"- **Recommendation:** {r3.get('recommendation', '-')}")
            output.append("")
            
            # 冷热温分析
            output.append("### 冷热温分析 (Hot/Warm/Cold)")
            if 'hot_warm_cold' in pro:
                hwc = pro['hot_warm_cold']
                output.append(f"- **Hot Numbers (热号):** `{', '.join(str(n) for n in hwc.get('hot', [])[:10])}`")
                output.append(f"- **Warm Numbers (温号):** `{', '.join(str(n) for n in hwc.get('warm', [])[:10])}`")
                output.append(f"- **Cold Numbers (冷号):** `{', '.join(str(n) for n in hwc.get('cold', [])[:10])}`")
            output.append("")
            
            # 重号分析
            output.append("### 重号分析 (Repeat Numbers)")
            if 'repeat_numbers' in pro:
                rn = pro['repeat_numbers']
                output.append(f"- **Expected Repeats:** {rn.get('expected_repeats', 0)} numbers from last draw")
                output.append(f"- **Top Repeat Candidates:** `{', '.join(str(n) for n in rn.get('top_repeat_candidates', [])[:8])}`")
            output.append("")
            
            # 邻号分析
            output.append("### 邻号分析 (Adjacent Numbers)")
            if 'adjacent_numbers' in pro:
                adj = pro['adjacent_numbers']
                output.append(f"- **Adjacent ±1:** `{', '.join(str(n) for n in adj.get('adjacent_1', [])[:10])}`")
                output.append(f"- **Adjacent ±2:** `{', '.join(str(n) for n in adj.get('adjacent_2', [])[:10])}`")
            output.append("")
            
            # 历史跟随
            output.append("### 历史跟随分析 (Historical Following)")
            if 'historical_following' in pro:
                hf = pro['historical_following']
                followers = hf.get('follower_numbers', [])[:10]
                output.append(f"- **Likely Followers:** `{', '.join(str(n) for n in followers)}`")
            output.append("")
            
            # 专业推荐
            output.append("### 🎯 Professional Pick 10 (专业推荐)")
            if 'professional_pick10' in pro:
                output.append(f"**Based on combined professional analysis:**")
                output.append(f"`{', '.join(str(n) for n in pro['professional_pick10'])}`")
            output.append("")
        
        # Section 8: Recommendation Analysis
        output.append("## 📋 Recommendation Analysis (推荐分析)")
        output.append("")
        
        analysis = result['heuristic']['analysis']
        output.append(f"- **Sum of Selection (选号和值):** {analysis['sum']}")
        output.append(f"- **Odd/Even Ratio (奇偶比):** {analysis['odd_count']}:{analysis['even_count']}")
        output.append(f"- **Prime/Composite (质合比):** {analysis['prime_count']}:{10 - analysis['prime_count']}")
        output.append(f"- **Average Score (平均得分):** {analysis['avg_score']:.3f}")
        output.append("")
        
        output.append("### Zone Coverage (区间覆盖)")
        for zone, nums in sorted(analysis['zone_distribution'].items()):
            output.append(f"- Zone {zone}: {nums}")
        output.append("")
        
        # Section 9: Confidence Details
        output.append("## 🔒 Prediction Confidence (预测置信度)")
        output.append("")
        
        conf = result['confidence']
        output.append(f"- **Overall Level (总体水平):** {conf['overall_level']}")
        output.append(f"- **Average Confidence (平均置信度):** {conf['average_confidence']:.2%}")
        output.append(f"- **Confidence Range:** {conf['min_confidence']:.2%} - {conf['max_confidence']:.2%}")
        output.append("")
        
        level_counts = conf.get('level_distribution', {})
        if level_counts:
            output.append("**Position Confidence Distribution:**")
            for level, count in sorted(level_counts.items()):
                output.append(f"- {level}: {count} positions")
        output.append("")
        
        # Section 10: Dynamic Weights
        output.append("## ⚖️ Model Weights (模型权重)")
        output.append("")
        for model, weight in sorted(result['dynamic_weights'].items(), key=lambda x: -x[1]):
            bar = "█" * int(weight * 50)
            output.append(f"- **{model.capitalize()}:** {weight:.1%} {bar}")
        output.append("")
        
        # Section 11: Statistics
        output.append("## 📊 Prediction Statistics")
        output.append("")
        output.append(f"- **Historical Data:** {len(self.data_processor.df)} records")
        output.append(f"- **Sequence Length:** {config.SEQUENCE_LENGTH} draws")
        output.append(f"- **Models Used:** {len(result['all_predictions'])} neural + statistical + heuristic + professional")
        output.append(f"- **Feature Dimensions:** {self.input_dim}")
        output.append(f"- **Analysis Methods:** 012路, 冷热温, 重号, 邻号, 历史跟随, 遗漏分析, 尾数分析, 区间分析")
        output.append("")
        
        # Footer
        output.append("---")
        output.append("*Generated by Enhanced KL8 Prediction System v2.0*")
        output.append("*基于深度学习与统计分析的彩票预测系统*")
        
        return "\n".join(output)
    
    def predict_and_save(self, output_path=None):
        """Make prediction and save to markdown file"""
        print("\n" + "="*60)
        print("ENHANCED KL8 LOTTERY PREDICTION SYSTEM")
        print("增强版快乐8彩票预测系统")
        print("="*60)
        
        # Get comprehensive prediction
        print("\nGenerating comprehensive prediction...")
        result = self.get_comprehensive_prediction()
        
        # Format report
        markdown_output = self.format_enhanced_report(result)
        
        # Determine output path
        if output_path is None:
            output_path = config.get_output_path()
        
        # Save to file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_output)
        
        print(f"\n✓ Prediction saved to: {output_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("PRIMARY RECOMMENDATION")
        print("="*60)
        print(f"\n🏆 Pick 10: {result['heuristic']['primary_pick10']}")
        print(f"\nReliability: {result['reliability']['level']} ({result['reliability']['total_score']:.2f})")
        print("-" * 60)
        
        print("\nStrategies:")
        for key, strategy in result['heuristic']['strategies'].items():
            print(f"  {strategy['name']}: {strategy['numbers']}")
        
        print("="*60)
        
        return result, output_path


if __name__ == "__main__":
    # Run prediction
    predictor = EnhancedKL8Predictor()
    
    # Load trained models if available
    predictor.load_checkpoints()
    
    # Generate prediction
    result, output_path = predictor.predict_and_save()
    
    print(f"\nPrediction complete! Check the results at:")
    print(f"  {output_path}")
