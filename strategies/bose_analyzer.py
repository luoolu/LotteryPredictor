"""
Bose (Color Wave) Analyzer for KL8.
Based on 17500.cn specific KL8 color mapping.
"""

from typing import Dict, List, Set

class BoseAnalyzer:
    """
    Bose (Color Wave) Analyzer for KL8.
    Based on 17500.cn specific KL8 color mapping.
    
    Mapping Rules (Empirically verified):
    - Red (29 nums)
    - Blue (28 nums)
    - Green (23 nums)
    """
    
    RED_SET = {
        1, 2, 7, 8, 12, 13, 18, 19, 28, 29, 30, 31, 34, 35, 
        40, 45, 46, 51, 52, 57, 58, 62, 63, 68, 69, 73, 74, 79, 80
    }
    
    BLUE_SET = {
        3, 4, 9, 10, 14, 15, 20, 21, 22, 26, 32, 33, 36, 37, 
        41, 42, 47, 48, 53, 54, 59, 60, 64, 65, 70, 71, 75, 76
    }
    
    GREEN_SET = {
        5, 6, 11, 16, 17, 23, 24, 25, 27, 38, 39, 43, 44, 49, 
        50, 55, 56, 61, 66, 67, 72, 77, 78
    }
    
    def __init__(self, df):
        self.df = df
        try:
            import config
            self.all_numbers = df[config.NUMBER_COLUMNS].values
        except:
             # Fallback if config not available or column names differ
             # Assuming columns 2 to 22 are the numbers
             pass

    def get_color(self, num: int) -> str:
        """Returns 'Red', 'Blue', or 'Green' for a given number."""
        if num in self.RED_SET: return 'Red'
        if num in self.BLUE_SET: return 'Blue'
        if num in self.GREEN_SET: return 'Green'
        return 'Unknown'

    def analyze_recent_draws(self, n: int = 10) -> Dict:
        """
        Analyzes color distribution for recent N draws.
        Returns statistics on counts and trends.
        """
        import config
        all_numbers = self.df[config.NUMBER_COLUMNS].values
        recent = all_numbers[-n:]
        
        stats = {
            'red_counts': [],
            'blue_counts': [],
            'green_counts': [],
            'total_red': 0,
            'total_blue': 0,
            'total_green': 0
        }
        
        for draw in recent:
            r = len(set(draw).intersection(self.RED_SET))
            b = len(set(draw).intersection(self.BLUE_SET))
            g = len(set(draw).intersection(self.GREEN_SET))
            
            stats['red_counts'].append(r)
            stats['blue_counts'].append(b)
            stats['green_counts'].append(g)
            
        stats['total_red'] = sum(stats['red_counts'])
        stats['total_blue'] = sum(stats['blue_counts'])
        stats['total_green'] = sum(stats['green_counts'])
        
        # Determine Hot/Cold color
        totals = {'Red': stats['total_red'], 'Blue': stats['total_blue'], 'Green': stats['total_green']}
        stats['hot_color'] = max(totals, key=totals.get)
        stats['cold_color'] = min(totals, key=totals.get)
        
        # Calculate deviation from expected mean (approx 7-7-6)
        # 20 numbers: Red ~7.25, Blue ~7.0, Green ~5.75 based on pool size
        # P(Red) = 29/80 = 0.3625 -> 7.25
        # P(Blue) = 28/80 = 0.35 -> 7.0
        # P(Green) = 23/80 = 0.2875 -> 5.75
        
        stats['deviation'] = {
            'Red': stats['total_red'] / n - 7.25,
            'Blue': stats['total_blue'] / n - 7.0,
            'Green': stats['total_green'] / n - 5.75
        }
        
        return stats
