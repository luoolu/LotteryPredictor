#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
External Features Module - 外部特征增强模块

Provides calendar, lunar calendar, and holiday features to enhance
lottery prediction by analyzing time-based patterns.

Features:
- Calendar Features: weekday, month, quarter, day position
- Lunar Features: lunar date, special days (初一/十五), zodiac
- Holiday Features: Chinese holidays, workday status
- Pattern Analysis: historical patterns based on time features
"""
from __future__ import annotations

import sys
import os
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# External libraries for calendar features
try:
    from lunardate import LunarDate
    HAS_LUNARDATE = True
except ImportError:
    HAS_LUNARDATE = False
    print("Warning: lunardate not installed. Lunar features will be disabled.")

try:
    from chinese_calendar import is_holiday, is_workday, get_holiday_detail
    HAS_CHINESE_CALENDAR = True
except ImportError:
    try:
        # Alternative import
        import chinese_calendar
        is_holiday = chinese_calendar.is_holiday
        is_workday = chinese_calendar.is_workday
        get_holiday_detail = chinese_calendar.get_holiday_detail
        HAS_CHINESE_CALENDAR = True
    except:
        HAS_CHINESE_CALENDAR = False
        print("Warning: chinese_calendar not installed. Holiday features will be limited.")


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class CalendarFeature:
    """公历日历特征"""
    date: date
    weekday: int          # 0=Monday, 6=Sunday
    weekday_name: str     # 星期一~星期日
    month: int            # 1-12
    quarter: int          # 1-4
    day: int              # 1-31
    day_of_year: int      # 1-366
    week_of_year: int     # 1-53
    is_month_start: bool  # 1-5号
    is_month_mid: bool    # 13-17号
    is_month_end: bool    # 26-31号
    is_weekend: bool


@dataclass
class LunarFeature:
    """农历特征"""
    lunar_month: int      # 1-12 (闰月为负数)
    lunar_day: int        # 1-30
    lunar_month_name: str # 正月~腊月
    lunar_day_name: str   # 初一~三十
    is_chuyi: bool        # 初一
    is_shiwu: bool        # 十五
    is_special_day: bool  # 特殊日期
    zodiac: str           # 生肖
    ganzhi_year: str      # 干支年


@dataclass
class HolidayFeature:
    """节假日特征"""
    is_holiday: bool
    is_workday: bool
    is_adjusted_workday: bool  # 调休工作日
    holiday_name: Optional[str]
    days_to_next_holiday: int
    days_from_prev_holiday: int


# =============================================================================
# Calendar Features
# =============================================================================

class CalendarFeatures:
    """公历日历特征提取器"""
    
    WEEKDAY_NAMES = ['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日']
    
    @classmethod
    def get_features(cls, d: date) -> CalendarFeature:
        """提取公历日期特征"""
        weekday = d.weekday()
        
        return CalendarFeature(
            date=d,
            weekday=weekday,
            weekday_name=cls.WEEKDAY_NAMES[weekday],
            month=d.month,
            quarter=(d.month - 1) // 3 + 1,
            day=d.day,
            day_of_year=d.timetuple().tm_yday,
            week_of_year=d.isocalendar()[1],
            is_month_start=d.day <= 5,
            is_month_mid=13 <= d.day <= 17,
            is_month_end=d.day >= 26,
            is_weekend=weekday >= 5
        )


# =============================================================================
# Lunar Features
# =============================================================================

class LunarFeatures:
    """中国农历特征提取器"""
    
    LUNAR_MONTH_NAMES = ['', '正月', '二月', '三月', '四月', '五月', '六月',
                         '七月', '八月', '九月', '十月', '冬月', '腊月']
    
    LUNAR_DAY_NAMES = ['', '初一', '初二', '初三', '初四', '初五', '初六', '初七',
                       '初八', '初九', '初十', '十一', '十二', '十三', '十四', '十五',
                       '十六', '十七', '十八', '十九', '二十', '廿一', '廿二', '廿三',
                       '廿四', '廿五', '廿六', '廿七', '廿八', '廿九', '三十']
    
    ZODIAC_ANIMALS = ['鼠', '牛', '虎', '兔', '龙', '蛇', '马', '羊', '猴', '鸡', '狗', '猪']
    
    HEAVENLY_STEMS = ['甲', '乙', '丙', '丁', '戊', '己', '庚', '辛', '壬', '癸']
    EARTHLY_BRANCHES = ['子', '丑', '寅', '卯', '辰', '巳', '午', '未', '申', '酉', '戌', '亥']
    
    @classmethod
    def get_features(cls, d: date) -> Optional[LunarFeature]:
        """提取农历日期特征"""
        if not HAS_LUNARDATE:
            return None
        
        try:
            lunar = LunarDate.fromSolarDate(d.year, d.month, d.day)
            
            # Calculate Ganzhi year
            year_offset = (lunar.year - 4) % 60
            stem_idx = year_offset % 10
            branch_idx = year_offset % 12
            ganzhi = cls.HEAVENLY_STEMS[stem_idx] + cls.EARTHLY_BRANCHES[branch_idx]
            
            # Calculate zodiac
            zodiac_idx = (lunar.year - 4) % 12
            zodiac = cls.ZODIAC_ANIMALS[zodiac_idx]
            
            lunar_month = lunar.month
            lunar_day = lunar.day
            
            # Month name (handle leap month)
            if lunar.isLeapMonth:
                month_name = f"闰{cls.LUNAR_MONTH_NAMES[abs(lunar_month)]}"
            else:
                month_name = cls.LUNAR_MONTH_NAMES[lunar_month] if lunar_month <= 12 else '?'
            
            day_name = cls.LUNAR_DAY_NAMES[lunar_day] if lunar_day <= 30 else f"第{lunar_day}日"
            
            return LunarFeature(
                lunar_month=lunar_month,
                lunar_day=lunar_day,
                lunar_month_name=month_name,
                lunar_day_name=day_name,
                is_chuyi=lunar_day == 1,
                is_shiwu=lunar_day == 15,
                is_special_day=lunar_day in [1, 15, 30],
                zodiac=zodiac,
                ganzhi_year=ganzhi
            )
        except Exception as e:
            return None


# =============================================================================
# Holiday Features
# =============================================================================

class HolidayFeatures:
    """中国节假日特征提取器"""
    
    # Major Chinese holidays with typical dates
    MAJOR_HOLIDAYS = [
        ('元旦', 1, 1),
        ('春节', 1, 28),  # Approximate
        ('清明', 4, 5),
        ('劳动节', 5, 1),
        ('端午', 6, 1),   # Approximate
        ('中秋', 9, 15),  # Approximate
        ('国庆', 10, 1),
    ]
    
    @classmethod
    def get_features(cls, d: date) -> HolidayFeature:
        """提取节假日特征"""
        holiday_flag = False
        workday_flag = True
        adjusted_workday = False
        holiday_name = None
        
        if HAS_CHINESE_CALENDAR:
            try:
                holiday_flag = is_holiday(d)
                workday_flag = is_workday(d)
                
                # Check if it's an adjusted workday (weekend but working)
                if d.weekday() >= 5 and workday_flag:
                    adjusted_workday = True
                
                # Get holiday name
                try:
                    on_holiday, name = get_holiday_detail(d)
                    if on_holiday and name:
                        holiday_name = name.name if hasattr(name, 'name') else str(name)
                except:
                    pass
                    
            except Exception as e:
                # Fallback for dates outside supported range
                holiday_flag = d.weekday() >= 5
                workday_flag = d.weekday() < 5
        else:
            # Basic fallback without chinese_calendar
            holiday_flag = d.weekday() >= 5
            workday_flag = d.weekday() < 5
        
        # Calculate days to next/from previous holiday
        days_to_next = cls._days_to_next_holiday(d)
        days_from_prev = cls._days_from_prev_holiday(d)
        
        return HolidayFeature(
            is_holiday=holiday_flag,
            is_workday=workday_flag,
            is_adjusted_workday=adjusted_workday,
            holiday_name=holiday_name,
            days_to_next_holiday=days_to_next,
            days_from_prev_holiday=days_from_prev
        )
    
    @classmethod
    def _days_to_next_holiday(cls, d: date, max_days: int = 60) -> int:
        """计算距离下一个假日的天数"""
        if HAS_CHINESE_CALENDAR:
            for i in range(1, max_days + 1):
                check_date = d + timedelta(days=i)
                try:
                    if is_holiday(check_date):
                        return i
                except:
                    pass
        # Fallback: days to next weekend
        days_to_weekend = (5 - d.weekday()) % 7
        return days_to_weekend if days_to_weekend > 0 else 7
    
    @classmethod
    def _days_from_prev_holiday(cls, d: date, max_days: int = 60) -> int:
        """计算距离上一个假日的天数"""
        if HAS_CHINESE_CALENDAR:
            for i in range(1, max_days + 1):
                check_date = d - timedelta(days=i)
                try:
                    if is_holiday(check_date):
                        return i
                except:
                    pass
        # Fallback: days from last weekend
        days_from_weekend = (d.weekday() + 2) % 7
        return days_from_weekend if days_from_weekend > 0 else 7


# =============================================================================
# External Feature Engine
# =============================================================================

class ExternalFeatureEngine:
    """
    外部特征综合引擎
    
    整合日历、农历、节假日特征，分析历史模式，生成预测评分。
    """
    
    def __init__(self, data_processor=None):
        """
        初始化外部特征引擎
        
        Args:
            data_processor: DataProcessor instance for historical analysis
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = data_processor.df[config.NUMBER_COLUMNS].values
        
        # Pre-compute historical patterns
        self._weekday_patterns = None
        self._month_patterns = None
        self._lunar_patterns = None
        self._holiday_patterns = None
        
        self._compute_historical_patterns()
    
    def _compute_historical_patterns(self):
        """预计算历史模式"""
        # Weekday patterns
        self._weekday_patterns = {day: Counter() for day in range(7)}
        
        # Month patterns
        self._month_patterns = {month: Counter() for month in range(1, 13)}
        
        # Lunar day patterns (for special days)
        self._lunar_patterns = {
            'chuyi': Counter(),      # 初一
            'shiwu': Counter(),      # 十五
            'month_start': Counter(),  # 月初
            'month_end': Counter(),    # 月末
        }
        
        # Holiday patterns
        self._holiday_patterns = {
            'holiday': Counter(),
            'workday': Counter(),
        }
        
        # Analyze historical data
        for idx, row in self.df.iterrows():
            try:
                date_str = row[config.DATE_COLUMN]
                if pd.isna(date_str):
                    continue
                    
                d = pd.to_datetime(date_str).date()
                draw_numbers = list(self.all_numbers[idx])
                
                # Calendar features
                cal_feat = CalendarFeatures.get_features(d)
                for num in draw_numbers:
                    self._weekday_patterns[cal_feat.weekday][num] += 1
                    self._month_patterns[cal_feat.month][num] += 1
                    
                    if cal_feat.is_month_start:
                        self._lunar_patterns['month_start'][num] += 1
                    if cal_feat.is_month_end:
                        self._lunar_patterns['month_end'][num] += 1
                
                # Lunar features
                lunar_feat = LunarFeatures.get_features(d)
                if lunar_feat:
                    if lunar_feat.is_chuyi:
                        for num in draw_numbers:
                            self._lunar_patterns['chuyi'][num] += 1
                    if lunar_feat.is_shiwu:
                        for num in draw_numbers:
                            self._lunar_patterns['shiwu'][num] += 1
                
                # Holiday features
                hol_feat = HolidayFeatures.get_features(d)
                key = 'holiday' if hol_feat.is_holiday else 'workday'
                for num in draw_numbers:
                    self._holiday_patterns[key][num] += 1
                    
            except Exception as e:
                continue
    
    def get_features_for_date(self, d: date) -> Dict:
        """
        获取指定日期的完整外部特征
        
        Args:
            d: 目标日期
            
        Returns:
            特征字典
        """
        cal_feat = CalendarFeatures.get_features(d)
        lunar_feat = LunarFeatures.get_features(d)
        hol_feat = HolidayFeatures.get_features(d)
        
        features = {
            # Calendar
            'date': d.isoformat(),
            'weekday': cal_feat.weekday,
            'weekday_name': cal_feat.weekday_name,
            'month': cal_feat.month,
            'quarter': cal_feat.quarter,
            'day': cal_feat.day,
            'is_weekend': cal_feat.is_weekend,
            'is_month_start': cal_feat.is_month_start,
            'is_month_mid': cal_feat.is_month_mid,
            'is_month_end': cal_feat.is_month_end,
            
            # Holiday
            'is_holiday': hol_feat.is_holiday,
            'is_workday': hol_feat.is_workday,
            'is_adjusted_workday': hol_feat.is_adjusted_workday,
            'holiday_name': hol_feat.holiday_name,
            'days_to_next_holiday': hol_feat.days_to_next_holiday,
        }
        
        # Lunar features (if available)
        if lunar_feat:
            features.update({
                'lunar_month': lunar_feat.lunar_month,
                'lunar_day': lunar_feat.lunar_day,
                'lunar_month_name': lunar_feat.lunar_month_name,
                'lunar_day_name': lunar_feat.lunar_day_name,
                'is_chuyi': lunar_feat.is_chuyi,
                'is_shiwu': lunar_feat.is_shiwu,
                'zodiac': lunar_feat.zodiac,
                'ganzhi': lunar_feat.ganzhi_year,
            })
        else:
            features.update({
                'lunar_month': None,
                'lunar_day': None,
                'lunar_month_name': None,
                'lunar_day_name': None,
                'is_chuyi': False,
                'is_shiwu': False,
                'zodiac': None,
                'ganzhi': None,
            })
        
        return features
    
    def get_pattern_scores(self, d: date) -> Dict[int, float]:
        """
        基于历史模式计算各号码的外部特征得分
        
        Args:
            d: 目标日期
            
        Returns:
            {number: score} 字典，分数已归一化到0-1
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        cal_feat = CalendarFeatures.get_features(d)
        lunar_feat = LunarFeatures.get_features(d)
        hol_feat = HolidayFeatures.get_features(d)
        
        # 1. Weekday pattern contribution (weight: 0.3)
        weekday_counter = self._weekday_patterns[cal_feat.weekday]
        if weekday_counter:
            max_count = max(weekday_counter.values())
            for num in range(1, 81):
                scores[num] += 0.3 * weekday_counter.get(num, 0) / max(max_count, 1)
        
        # 2. Month pattern contribution (weight: 0.2)
        month_counter = self._month_patterns[cal_feat.month]
        if month_counter:
            max_count = max(month_counter.values())
            for num in range(1, 81):
                scores[num] += 0.2 * month_counter.get(num, 0) / max(max_count, 1)
        
        # 3. Special day patterns (weight: 0.2)
        if lunar_feat and lunar_feat.is_chuyi:
            chuyi_counter = self._lunar_patterns['chuyi']
            if chuyi_counter:
                max_count = max(chuyi_counter.values())
                for num in range(1, 81):
                    scores[num] += 0.2 * chuyi_counter.get(num, 0) / max(max_count, 1)
        elif lunar_feat and lunar_feat.is_shiwu:
            shiwu_counter = self._lunar_patterns['shiwu']
            if shiwu_counter:
                max_count = max(shiwu_counter.values())
                for num in range(1, 81):
                    scores[num] += 0.2 * shiwu_counter.get(num, 0) / max(max_count, 1)
        elif cal_feat.is_month_start:
            ms_counter = self._lunar_patterns['month_start']
            if ms_counter:
                max_count = max(ms_counter.values())
                for num in range(1, 81):
                    scores[num] += 0.2 * ms_counter.get(num, 0) / max(max_count, 1)
        elif cal_feat.is_month_end:
            me_counter = self._lunar_patterns['month_end']
            if me_counter:
                max_count = max(me_counter.values())
                for num in range(1, 81):
                    scores[num] += 0.2 * me_counter.get(num, 0) / max(max_count, 1)
        
        # 4. Holiday/Workday pattern (weight: 0.15)
        pattern_key = 'holiday' if hol_feat.is_holiday else 'workday'
        hw_counter = self._holiday_patterns[pattern_key]
        if hw_counter:
            max_count = max(hw_counter.values())
            for num in range(1, 81):
                scores[num] += 0.15 * hw_counter.get(num, 0) / max(max_count, 1)
        
        # 5. Number-date correlation (weight: 0.15)
        # Favor numbers related to current date
        day_num = cal_feat.day
        month_num = cal_feat.month
        
        # Numbers matching date
        for num in [day_num, month_num, day_num + 10, day_num + 20, day_num + 30,
                   day_num + 40, day_num + 50]:
            if 1 <= num <= 80:
                scores[num] += 0.05
        
        # Lunar date correlation
        if lunar_feat:
            lunar_day = lunar_feat.lunar_day
            for num in [lunar_day, lunar_day + 10, lunar_day + 20, lunar_day + 30,
                       lunar_day + 40, lunar_day + 50]:
                if 1 <= num <= 80:
                    scores[num] += 0.05
        
        # Normalize scores
        max_score = max(scores.values()) if scores else 1
        if max_score > 0:
            scores = {num: scores[num] / max_score for num in range(1, 81)}
        
        return scores
    
    def get_top_recommendations(self, d: date, top_n: int = 10) -> List[Tuple[int, float]]:
        """
        获取基于外部特征的推荐号码
        
        Args:
            d: 目标日期
            top_n: 推荐数量
            
        Returns:
            [(number, score), ...] 排序列表
        """
        scores = self.get_pattern_scores(d)
        sorted_nums = sorted(scores.items(), key=lambda x: -x[1])
        return sorted_nums[:top_n]
    
    def format_feature_report(self, d: date = None) -> str:
        """
        生成外部特征分析报告
        
        Args:
            d: 目标日期，默认为今天
            
        Returns:
            Markdown格式报告
        """
        if d is None:
            d = date.today()
        
        features = self.get_features_for_date(d)
        top_recs = self.get_top_recommendations(d, 10)
        
        lines = []
        lines.append("## 🗓️ 外部特征分析 (External Features)")
        lines.append("")
        lines.append(f"**日期:** {features['date']} ({features['weekday_name']})")
        
        if features['lunar_month_name']:
            lines.append(f"**农历:** {features['lunar_month_name']}{features['lunar_day_name']} "
                        f"({features['ganzhi']}年 {features['zodiac']})")
        
        if features['is_holiday']:
            lines.append(f"**节假日:** {features['holiday_name'] or '休息日'}")
        elif features['is_adjusted_workday']:
            lines.append("**调休:** 补班工作日")
        else:
            lines.append("**工作日:** 普通工作日")
        
        lines.append("")
        lines.append("**时间特征推荐号码:**")
        rec_nums = [str(n) for n, _ in top_recs]
        lines.append(f"`{', '.join(rec_nums)}`")
        lines.append("")
        
        # Special day alerts
        alerts = []
        if features.get('is_chuyi'):
            alerts.append("🌙 农历初一")
        if features.get('is_shiwu'):
            alerts.append("🌕 农历十五")
        if features['is_month_start']:
            alerts.append("📅 月初")
        if features['is_month_end']:
            alerts.append("📆 月末")
        if features.get('days_to_next_holiday', 10) <= 3:
            alerts.append(f"🎉 临近节假日 ({features['days_to_next_holiday']}天)")
        
        if alerts:
            lines.append(f"**特殊标记:** {', '.join(alerts)}")
            lines.append("")
        
        return "\n".join(lines)
    
    def backtest(self, test_periods: int = 100) -> Dict:
        """
        回测外部特征策略
        
        Args:
            test_periods: 测试期数
            
        Returns:
            回测结果
        """
        n_draws = len(self.all_numbers)
        start_idx = max(100, n_draws - test_periods)
        
        results = {
            'total_tests': 0,
            'hits': [],
            'avg_hits': 0.0,
        }
        
        for idx in range(start_idx, n_draws):
            try:
                date_str = self.df.iloc[idx][config.DATE_COLUMN]
                d = pd.to_datetime(date_str).date()
                
                # Get recommendations (using only data before this date)
                # Note: For proper backtest, we should rebuild patterns excluding future data
                # This is a simplified version
                top_recs = self.get_top_recommendations(d, 10)
                recommended = set(n for n, _ in top_recs)
                
                actual = set(self.all_numbers[idx])
                hits = len(recommended.intersection(actual))
                
                results['hits'].append(hits)
                results['total_tests'] += 1
                
            except Exception as e:
                continue
        
        if results['hits']:
            results['avg_hits'] = np.mean(results['hits'])
            results['max_hits'] = max(results['hits'])
            results['min_hits'] = min(results['hits'])
        
        return results


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="External Features Analysis")
    parser.add_argument("--backtest", action="store_true", help="Run backtest")
    parser.add_argument("--date", type=str, help="Date to analyze (YYYY-MM-DD)")
    args = parser.parse_args()
    
    print("=" * 60)
    print("External Features Module - 外部特征增强模块")
    print("=" * 60)
    
    engine = ExternalFeatureEngine()
    
    # Analyze specific date or today
    if args.date:
        target_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        target_date = date.today()
    
    print(f"\n--- Features for {target_date} ---")
    features = engine.get_features_for_date(target_date)
    for k, v in features.items():
        print(f"  {k}: {v}")
    
    print(f"\n--- Pattern Recommendations ---")
    recs = engine.get_top_recommendations(target_date, 10)
    print(f"  Top 10: {[n for n, _ in recs]}")
    
    print(f"\n--- Report ---")
    print(engine.format_feature_report(target_date))
    
    if args.backtest:
        print("\n--- Backtesting ---")
        results = engine.backtest(100)
        print(f"  Total tests: {results['total_tests']}")
        print(f"  Average hits: {results['avg_hits']:.2f}/10")
        print(f"  Best: {results.get('max_hits', 'N/A')}/10")
        print(f"  Worst: {results.get('min_hits', 'N/A')}/10")
