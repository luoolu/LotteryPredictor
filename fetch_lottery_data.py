#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Lottery Data Fetcher
====================
从 17500.cn 获取彩票历史数据（DLT/KL8/SSQ）

Features:
- 支持命令行参数选择获取的彩票类型
- 自动重试和超时处理
- 数据验证和日志记录
- 与项目 config.py 集成

Usage:
    python fetch_lottery_data.py              # 获取所有彩票数据
    python fetch_lottery_data.py --kl8-only   # 仅获取 KL8 数据
    python fetch_lottery_data.py --lottery kl8 ssq  # 获取指定类型
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

import config

# =============================================================================
# Logging Configuration
# =============================================================================
def setup_logger(name: str = "lottery_fetcher") -> logging.Logger:
    """配置并返回日志记录器"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = setup_logger()


# =============================================================================
# Data Classes
# =============================================================================
@dataclass
class LotteryConfig:
    """彩票类型配置"""
    name: str                    # 彩票名称 (kl8, ssq, dlt)
    url: str                     # 数据源 URL
    columns: List[str]           # CSV 列名
    output_dir: Path             # 输出目录
    number_columns: List[str] = field(default_factory=list)  # 号码列名


# =============================================================================
# Lottery Configurations
# =============================================================================
# 基础目录
DATA_DIR = Path(config.DATA_DIR).parent  # data/

KL8_CONFIG = LotteryConfig(
    name="kl8",
    url="https://data.17500.cn/kl8_asc.txt",
    columns=[
        "开奖期号", "Date",
        "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10",
        "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19", "k20",
        "本期销售金额", "选十玩法奖池金额",
        "选十中十注数", "单注奖金_十中十",
        "选十中九注数", "单注奖金_十中九",
        "选十中八注数", "单注奖金_十中八",
        "选十中七注数", "单注奖金_十中七",
        "选十中六注数", "单注奖金_十中六",
        "选十中五注数", "单注奖金_十中五",
        "选十中零注数", "单注奖金_十中零",
        "选九中九注数", "单注奖金_九中九",
        "选九中八注数", "单注奖金_九中八",
        "选九中七注数", "单注奖金_九中七",
        "选九中六注数", "单注奖金_九中六",
        "选九中五注数", "单注奖金_九中五",
        "选九中四注数", "单注奖金_九中四",
        "选九中零注数", "单注奖金_九中零",
        "选八中八注数", "单注金额_八中八",
        "选八中七注数", "单注金额_八中七",
        "选八中六注数", "单注金额_八中六",
        "选八中五注数", "单注金额_八中五",
        "选八中四注数", "单注金额_八中四",
        "选八中零注数", "单注金额_八中零",
        "选七中七注数", "单注金额_七中七",
        "选七中六注数", "单注金额_七中六",
        "选七中五注数", "单注金额_七中五",
        "选七中四注数", "单注金额_七中四",
        "选七中零注数", "单注金额_七中零",
        "选六中六注数", "单注金额_六中六",
        "选六中五注数", "单注金额_六中五",
        "选六中四注数", "单注金额_六中四",
        "选六中三注数", "单注金额_六中三",
        "选五中五注数", "单注金额_五中五",
        "选五中四注数", "单注金额_五中四",
        "选五中三注数", "单注金额_五中三",
        "选四中四注数", "单注金额_四中四",
        "选四中三注数", "单注金额_四中三",
        "选四中二注数", "单注金额_四中二",
        "选三中三注数", "单注金额_三中三",
        "选三中二注数", "单注金额_三中二",
        "选二中二注数", "单注金额_二中二",
        "选一中一注数", "单注金额_一中一",
    ],
    output_dir=DATA_DIR / "kl8",
    number_columns=[f"k{i:02d}" for i in range(1, 21)],
)

SSQ_CONFIG = LotteryConfig(
    name="ssq",
    url="https://data.17500.cn/ssq_asc.txt",
    columns=[
        "开奖期号", "Date",
        "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "xs1", "xs2", "xs3", "xs4", "xs5", "xs6", "xs7",
        "投注总额", "奖池金额",
        "一等注数", "一等金额",
        "二等注数", "二等金额",
        "三等注数", "三等金额",
        "四等注数", "四等金额",
        "五等注数", "五等金额",
        "六等注数",
    ],
    output_dir=DATA_DIR / "ssq",
    number_columns=["s1", "s2", "s3", "s4", "s5", "s6", "s7"],
)

DLT_CONFIG = LotteryConfig(
    name="dlt",
    url="https://data.17500.cn/dlt_asc.txt",
    columns=[
        "开奖期号", "Date",
        "d1", "d2", "d3", "d4", "d5", "d6", "d7",
        "sd1", "sd2", "sd3", "sd4", "sd5", "sd6", "sd7",
        "投注总额", "滚入下期一等奖池",
        "一等注数", "单注奖金_一等",
        "二等注数", "单注奖金_二等",
        "三等注数", "单注奖金_三等",
        "四等注数", "单注奖金_四等",
        "五等注数", "单注奖金_五等",
        "六等注数", "单注奖金_六等",
        "七等注数", "单注奖金_七等",
        "八等注数", "单注奖金_八等",
        "追加一等注数", "单注奖金_追加一等",
        "追加二等注数", "单注奖金_追加二等",
        "追加三等注数", "单注奖金_追加三等",
        "附加玩法投注总额", "一等奖注数", "单注奖金_附加",
        "r1", "r2",
    ],
    output_dir=DATA_DIR / "dlt",
    number_columns=["d1", "d2", "d3", "d4", "d5", "d6", "d7"],
)

# 配置映射
LOTTERY_CONFIGS = {
    "kl8": KL8_CONFIG,
    "ssq": SSQ_CONFIG,
    "dlt": DLT_CONFIG,
}


# =============================================================================
# HTTP Client
# =============================================================================
class HTTPClient:
    """HTTP 客户端，支持重试和超时"""
    
    def __init__(self, timeout: float = 15.0, max_retries: int = 5):
        self.timeout = timeout
        self.session = self._create_session(max_retries)
    
    def _create_session(self, max_retries: int) -> requests.Session:
        """创建配置好的 requests Session"""
        session = requests.Session()
        retries = Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            backoff_factor=0.8,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retries, pool_connections=4, pool_maxsize=8)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        return session
    
    def fetch_text(self, url: str) -> str:
        """获取 URL 内容并返回文本"""
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} for {url}")
        
        # 自动检测编码
        if not response.encoding:
            response.encoding = response.apparent_encoding or "utf-8"
        
        # 规范化换行符
        text = response.text
        return text.replace("\r\n", "\n").replace("\r", "\n")


# =============================================================================
# Data Fetcher
# =============================================================================
class LotteryDataFetcher:
    """彩票数据获取器"""
    
    def __init__(self):
        self.client = HTTPClient()
    
    def fetch(self, lottery_config: LotteryConfig) -> Optional[pd.DataFrame]:
        """
        获取指定彩票的历史数据
        
        Args:
            lottery_config: 彩票配置
            
        Returns:
            DataFrame 或 None（如果获取失败）
        """
        name = lottery_config.name.upper()
        logger.info(f"正在获取 {name} 数据: {lottery_config.url}")
        
        try:
            text = self.client.fetch_text(lottery_config.url)
        except Exception as e:
            logger.error(f"获取 {name} 失败: {e}")
            return None
        
        # 解析数据
        try:
            df = pd.read_csv(
                StringIO(text),
                sep=r"\s+",
                header=None,
                names=lottery_config.columns,
                engine="python",
                on_bad_lines="skip",
            )
        except Exception as e:
            logger.error(f"解析 {name} 数据失败: {e}")
            return None
        
        # 按日期排序
        if "Date" in df.columns:
            df = df.sort_values("Date").reset_index(drop=True)
        
        # 保存数据
        self._save_data(df, lottery_config)
        
        return df
    
    def _save_data(self, df: pd.DataFrame, lottery_config: LotteryConfig) -> None:
        """保存数据到 CSV 文件"""
        name = lottery_config.name
        output_dir = lottery_config.output_dir
        
        # 确保输出目录存在
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存完整数据
        full_path = output_dir / f"{name}_data.csv"
        df.to_csv(full_path, index=False, encoding="utf-8")
        logger.info(f"✓ {name.upper()} 完整数据已保存: {full_path} ({len(df)} 条记录)")
        
        # 保存最新日期子集
        try:
            latest_date = df["Date"].iloc[-1]
            keep_cols = ["Date"] + lottery_config.number_columns
            latest_df = df[keep_cols]
            latest_path = output_dir / f"{name}_{latest_date}.csv"
            latest_df.to_csv(latest_path, index=False, encoding="utf-8")
            logger.info(f"✓ {name.upper()} 最新数据已保存: {latest_path}")
        except Exception as e:
            logger.warning(f"保存 {name.upper()} 最新子集失败: {e}")
    
    def fetch_all(self, lottery_types: Optional[List[str]] = None) -> dict:
        """
        获取多种彩票数据
        
        Args:
            lottery_types: 要获取的彩票类型列表，None 表示获取所有
            
        Returns:
            dict: {彩票名称: DataFrame}
        """
        if lottery_types is None:
            lottery_types = list(LOTTERY_CONFIGS.keys())
        
        results = {}
        for lottery_type in lottery_types:
            if lottery_type not in LOTTERY_CONFIGS:
                logger.warning(f"未知彩票类型: {lottery_type}")
                continue
            
            df = self.fetch(LOTTERY_CONFIGS[lottery_type])
            if df is not None:
                results[lottery_type] = df
        
        return results


# =============================================================================
# CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="从 17500.cn 获取彩票历史数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python fetch_lottery_data.py              # 获取所有彩票数据
  python fetch_lottery_data.py --kl8-only   # 仅获取 KL8 数据
  python fetch_lottery_data.py -l kl8 ssq   # 获取 KL8 和 SSQ 数据
        """,
    )
    parser.add_argument(
        "-l", "--lottery",
        nargs="+",
        choices=["kl8", "ssq", "dlt"],
        help="指定要获取的彩票类型",
    )
    parser.add_argument(
        "--kl8-only",
        action="store_true",
        help="仅获取 KL8 数据（等同于 -l kl8）",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="显示详细日志",
    )
    return parser.parse_args()


def main():
    """主入口"""
    args = parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # 确定要获取的彩票类型
    if args.kl8_only:
        lottery_types = ["kl8"]
    elif args.lottery:
        lottery_types = args.lottery
    else:
        lottery_types = None  # 获取所有
    
    # 获取数据
    fetcher = LotteryDataFetcher()
    
    logger.info("=" * 60)
    logger.info(f"彩票数据获取 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    results = fetcher.fetch_all(lottery_types)
    
    # 输出汇总
    logger.info("=" * 60)
    logger.info("获取完成汇总:")
    for name, df in results.items():
        latest_date = df["Date"].iloc[-1] if "Date" in df.columns else "N/A"
        logger.info(f"  - {name.upper()}: {len(df)} 条记录, 最新日期: {latest_date}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
