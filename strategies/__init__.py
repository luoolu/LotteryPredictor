"""Strategies package for KL8 lottery prediction"""
from .jackpot_strategy import JackpotAnalyzer, OverdueJackpotStrategy, ShortTermJackpotStrategy
from .statistical_model import StatisticalModel

__all__ = ['JackpotAnalyzer', 'OverdueJackpotStrategy', 'ShortTermJackpotStrategy', 'StatisticalModel']
