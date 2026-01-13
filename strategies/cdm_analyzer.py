import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter

class CDMAnalyzer:
    """
    Implements the Compound-Dirichlet-Multinomial (CDM) model and '3-Strategy' cycle analysis 
    from arXiv:2403.12836.
    
    The CDM model assumes lottery numbers are drawn from a Dirichlet-Multinomial distribution.
    The '3-Strategy' suggests analyzing the 'streaks' or 'stretches' of model success to 
    time bets.
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize with historical lottery data.
        
        Args:
            data (pd.DataFrame): DataFrame containing lottery draw history. 
                                 Must have columns for winning numbers (e.g., 'num1'...'num20' or combined).
        """
        self.data = data
        self.total_numbers = 80
        self.alpha_params = {}
        self.predicted_probs = {}
        # Euler-Mascheroni constant
        self.gamma_const = 0.57721566490

    def fit(self, recent_window: int = 200):
        """
        Fit the CDM model parameters using Maximum Likelihood Estimation concepts 
        approximated for the specific case described in the paper.
        
        In the paper (Eq 27), the prediction model effectively weights recent frequency.
        E[z_j] ~ alpha_j + n_j
        where n_j is the count in the observed history and alpha_j is the prior.
        
        For a large N (history), MLE roughly converges to relative frequency.
        We will use a sliding window to capture local 'alpha' dynamics.
        """
        # Focus on recent history for dynamic adaptation, or full history for long-term alpha
        df_recent = self.data.tail(recent_window)
        
        # Flatten all numbers to get counts (n_j)
        all_numbers = []
        for col in [c for c in df_recent.columns if c.startswith('num') or c in [f'n{i}' for i in range(1, 21)]]:
            all_numbers.extend(df_recent[col].dropna().values)
            
        counts = Counter(all_numbers)
        total_draws = len(df_recent)
        
        # Parameter Estimation (Simplified MLE based on Paper Section 5.1/5.3)
        # The paper suggests alpha_j ~ frequency or main diagonal estimates.
        # We will use the count n_j directly as the primary driver for E[z_j] 
        # as per Eq 27: E[z_j] = (alpha_j + n_j) / (alpha_0 + n_total) * Z_size
        # Since we just want ranking, we can rank by (alpha_j + n_j).
        # We'll assume a uniform flat prior alpha_j = 1 for smoothing (Dirichlet prior).
        
        scores = {}
        for num in range(1, self.total_numbers + 1):
            n_j = counts.get(num, 0)
            # Alpha_j = 1 (Laplace smoothing / uniform prior)
            alpha_j = 1.0 
            
            # Predictive Score ~ alpha_j + n_j
            scores[num] = alpha_j + n_j
            
        # Normalize to probability-like scores
        total_score = sum(scores.values())
        self.predicted_probs = {k: v / total_score for k, v in scores.items()}
        
        return self.predicted_probs

    def get_top_recommendations(self, top_n: int = 20) -> List[int]:
        """Return top N numbers based on CDM scores."""
        sorted_nums = sorted(self.predicted_probs.items(), key=lambda x: x[1], reverse=True)
        return [num for num, score in sorted_nums[:top_n]]

    def analyze_performance_cycles(self, test_window: int = 100, hit_threshold: int = 5) -> Dict:
        """
        Backtest the model to find 'Stretches' (time between successes).
        
        Args:
            test_window (int): How many past draws to analyze for the cycle check.
            hit_threshold (int): minimal hits in a draw to consider it a 'win' for analysis
                                 (Paper uses jackpot wins, but for KL8 we use a high hit count like 10/20 or top tier).
                                 For KL8 20/80, hitting 5+ in a small selection is good.
                                 Let's define 'Success' as: Top 20 recommendations contain >= 5 winners.
                                 
        Returns:
            Dict containing cycle analysis (current stretch, avg stretch, advice).
        """
        # We simulate the past `test_window` draws
        stretches = []
        current_stretch = 0
        last_win_index = -1
        
        # We need to walk backwards from (now - 1) to (now - test_window)
        # But for 'stretches', it's easier to walk chronologically from past to present
        
        # Taking a slice of data to act as "past reality"
        # We fit on data BEFORE the test point, then predict the test point.
        
        # Optimization: Don't re-fit fully every time, just use a sliding frequency count.
        # For simplicity/speed here: we will use a static fit from the "training" data 
        # (data *after* the test index in our reversed DF, i.e., older data)
        
        history_depth = 50 # matches training window partial
        
        hits_log = []
        
        # Check last `test_window` draws
        for i in range(test_window):
            # i=0 is the most recent past draw (data.iloc[0]) if we haven't seen it yet? 
            # Actually self.data usually has most recent at top (index 0).
            # So we check index `test_window - 1 - i` to go chronological?
            # Let's go index 0 (most recent) to test_window (older).
            
            target_idx = i
            target_draw = self.data.iloc[target_idx]
            
            # Winning numbers for this target draw
            winning_nums = set()
            for col in [c for c in self.data.columns if c.startswith('num') or c in [f'n{j}' for j in range(1, 21)]]:
                val = target_draw[col]
                if pd.notna(val):
                    winning_nums.add(int(val))
            
            # Predict using data OLDER than this draw (index > target_idx)
            # We'll take a window of `history_depth` immediately following target_idx
            train_slice = self.data.iloc[target_idx+1 : target_idx+1+history_depth]
            
            if len(train_slice) < 10:
                continue # Not enough data
                
            # Quick Fit
            all_train_nums = []
            for col in [c for c in train_slice.columns if c.startswith('num') or c in [f'n{j}' for j in range(1, 21)]]:
                all_train_nums.extend(train_slice[col].dropna().values)
            counts = Counter(all_train_nums)
            
            # Predict
            preds = [n for n, c in counts.most_common(20)] # Top 20 freq
            
            # Check hits
            hit_count = len(winning_nums.intersection(set(preds)))
            is_win = hit_count >= hit_threshold
            
            hits_log.append({
                'draw_index': target_idx,
                'is_win': is_win, 
                'hits': hit_count
            })
            
        # hits_log is ordered Recent -> Old
        # Let's find 'Current Stretch' (draws since last win)
        current_stretch = 0
        for entry in hits_log:
            if entry['is_win']:
                break
            current_stretch += 1
            
        # Find historical stretches
        past_stretches = []
        running_count = 0
        found_first_win_from_now = False
        
        # Iterate Old -> Recent to build stats? 
        # Or just parse the log.
        # Let's parse the log (Recent -> Old).
        # The 'current_stretch' is the first one.
        # The next stretches are between wins.
        
        temp_stretch = 0
        # Skip the current non-win period
        start_counting = False
        
        # Re-traverse logical order? No, just list the gaps.
        # Draw: W L L W L W ...
        # Log: [W, L, L, W, L, W, ...] (if reversed? data.iloc[0] is most recent)
        # hits_log[0] is Most Recent.
        
        # If hits_log[0] is Win, current_stretch = 0.
        # If hits_log[0] is Lose, hits_log[1] is Lose, hits_log[2] is Win.
        # Current stretch = 2. 
        # Then we look for next win.
        
        win_indices = [i for i, x in enumerate(hits_log) if x['is_win']]
        
        if not win_indices:
            return {
                "status": "Cold",
                "current_stretch": len(hits_log),
                "avg_stretch": ">" + str(len(hits_log)),
                "advice": "Model is extremely cold. Use with caution or wait."
            }
            
        # Calculate gaps between wins
        # win_indices might be [2, 5, 10]
        # Gap 1: 5 - 2 - 1 = 2 (index 3, 4 were losses)
        # Gap 2: 10 - 5 - 1 = 4 (index 6,7,8,9 were losses)
        
        gaps = []
        for j in range(len(win_indices) - 1):
            gap = win_indices[j+1] - win_indices[j] - 1
            gaps.append(gap)
            
        avg_stretch = np.mean(gaps) if gaps else 0
        
        # Cycle Status
        # Paper says: "Short-stretch" vs "Long-stretch".
        # If current_stretch > avg_stretch, we might be "due" or it's a "Long" cycle.
        # If we just had a win (current_stretch low), we might be in a "Hot" cluster.
        
        status = "Neutral"
        advice = "Standard betting."
        
        if current_stretch > (avg_stretch * 1.5):
            status = "Cold (Long Stretch)"
            advice = "Model is overdue. Consider small progressive bets if you believe in mean reversion, or avoid if trend following."
        elif current_stretch < (avg_stretch * 0.5) and hits_log[0]['is_win']:
             status = "Hot (Winning)"
             advice = "Model is currently hot. Good time to follow."
        elif len(gaps) > 0 and current_stretch > avg_stretch:
             status = "Cooling"
             advice = "Stretch is longer than average."
             
        return {
            "status": status,
            "current_stretch": current_stretch,
            "avg_stretch": round(avg_stretch, 1),
            "advice": advice,
            "recent_win_rate": f"{len(win_indices)}/{len(hits_log)}"
        }
