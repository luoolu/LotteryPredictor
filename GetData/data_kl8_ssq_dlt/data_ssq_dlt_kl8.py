#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Robust data fetcher for DLT / KL8 / SSQ
- Uses relative paths derived from this file's directory (…/GetData/data/)
- Adds retry, timeout, robust decoding, and CSV parsing safeguards
- Writes both the full dataset and the latest-date subset
"""
from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Optional, List, Iterable, Tuple, Dict
from datetime import datetime
import logging
from io import StringIO

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry


# -----------------------------
# Logging
# -----------------------------
logger = logging.getLogger("dataAll")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# -----------------------------
# Constants & Paths
# -----------------------------
THIS_FILE = Path(__file__).resolve()
# dataAll.py is expected in: <project>/kl8/GetData/data/dataAll.py  (or .../GetData/data/)
# Save all outputs relative to the directory containing this file:
DATA_DIR = THIS_FILE.parent  # .../GetData/data
DLT_DIR = DATA_DIR / "dlt"
KL8_DIR = DATA_DIR / "kl8"
SSQ_DIR = DATA_DIR / "ssq"

for p in [DLT_DIR, KL8_DIR, SSQ_DIR]:
    p.mkdir(parents=True, exist_ok=True)


# -----------------------------
# HTTP helpers
# -----------------------------
def make_session() -> requests.Session:
    sess = requests.Session()
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=4, pool_maxsize=8)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return sess


def fetch_text(url: str, timeout: float = 10.0) -> str:
    sess = make_session()
    resp = sess.get(url, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} for {url}")
    # Let requests guess encoding; fall back to UTF-8
    if not resp.encoding:
        resp.encoding = resp.apparent_encoding or "utf-8"
    text = resp.text
    # Some sources may still carry stray \r; normalize
    return text.replace("\r\n", "\n").replace("\r", "\n")


# -----------------------------
# DLT
# -----------------------------
def get_dlt_data() -> Optional[pd.DataFrame]:
    """Fetch and save DLT datasets."""
    url = "https://data.17500.cn/dlt_asc.txt"
    logger.info("Fetching DLT data from %s", url)
    try:
        text = fetch_text(url)
    except Exception as e:
        logger.error("Failed to fetch DLT: %s", e)
        return None

    columns: List[str] = [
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
        "r1", "r2"
    ]

    try:
        df = pd.read_csv(
            StringIO(text),
            sep=r"\s+",
            header=None,
            names=columns,
            engine="python",
            on_bad_lines="skip",
        )
    except Exception as e:
        logger.error("Failed to parse DLT text: %s", e)
        return None

    # Ensure sorted by date to make 'latest' deterministic
    if "Date" in df.columns:
        df = df.sort_values("Date").reset_index(drop=True)

    # Save full
    dlt_full = DLT_DIR / "dlt_data.csv"
    df.to_csv(dlt_full, index=False, encoding="utf-8")
    logger.info("DLT full data saved: %s", dlt_full)

    # Save latest-date subset
    try:
        latest_date = df["Date"].iloc[-1]
        keep_cols = ["Date", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]
        latest_df = df[keep_cols]
        latest_path = DLT_DIR / f"dlt_{latest_date}.csv"
        latest_df.to_csv(latest_path, index=False, encoding="utf-8")
        logger.info("DLT latest-date subset saved: %s", latest_path)
    except Exception as e:
        logger.warning("Failed to save DLT latest subset: %s", e)

    return df


# -----------------------------
# KL8
# -----------------------------
def _to_int_numeral(x) -> Optional[int]:
    """Convert '1,234'/'1234.0' to int; return None if not convertible."""
    if pd.isna(x):
        return None
    s = str(x).replace(",", "")
    try:
        return int(float(s))
    except Exception:
        return None


def get_kl8_data() -> Optional[pd.DataFrame]:
    """Fetch and save KL8 datasets."""
    url = "https://data.17500.cn/kl8_asc.txt"
    logger.info("Fetching KL8 data from %s", url)
    try:
        text = fetch_text(url)
    except Exception as e:
        logger.error("Failed to fetch KL8: %s", e)
        return None

    columns: List[str] = [
        "开奖期号", "Date",
        "k01","k02","k03","k04","k05","k06","k07","k08","k09","k10",
        "k11","k12","k13","k14","k15","k16","k17","k18","k19","k20",
        "本期销售金额","选十玩法奖池金额",
        "选十中十注数","单注奖金_十中十",
        "选十中九注数","单注奖金_十中九",
        "选十中八注数","单注奖金_十中八",
        "选十中七注数","单注奖金_十中七",
        "选十中六注数","单注奖金_十中六",
        "选十中五注数","单注奖金_十中五",
        "选十中零注数","单注奖金_十中零",
        "选九中九注数","单注奖金_九中九",
        "选九中八注数","单注奖金_九中八",
        "选九中七注数","单注奖金_九中七",
        "选九中六注数","单注奖金_九中六",
        "选九中五注数","单注奖金_九中五",
        "选九中四注数","单注奖金_九中四",
        "选九中零注数","单注奖金_九中零",
        "选八中八注数","单注金额_八中八",
        "选八中七注数","单注金额_八中七",
        "选八中六注数","单注金额_八中六",
        "选八中五注数","单注金额_八中五",
        "选八中四注数","单注金额_八中四",
        "选八中零注数","单注金额_八中零",
        "选七中七注数","单注金额_七中七",
        "选七中六注数","单注金额_七中六",
        "选七中五注数","单注金额_七中五",
        "选七中四注数","单注金额_七中四",
        "选七中零注数","单注金额_七中零",
        "选六中六注数","单注金额_六中六",
        "选六中五注数","单注金额_六中五",
        "选六中四注数","单注金额_六中四",
        "选六中三注数","单注金额_六中三",
        "选五中五注数","单注金额_五中五",
        "选五中四注数","单注金额_五中四",
        "选五中三注数","单注金额_五中三",
        "选四中四注数","单注金额_四中四",
        "选四中三注数","单注金额_四中三",
        "选四中二注数","单注金额_四中二",
        "选三中三注数","单注金额_三中三",
        "选三中二注数","单注金额_三中二",
        "选二中二注数","单注金额_二中二",
        "选一中一注数","单注金额_一中一",
    ]

    try:
        df = pd.read_csv(
            StringIO(text),
            sep=r"\s+",
            header=None,
            names=columns,
            engine="python",
            on_bad_lines="skip",
        )
    except Exception as e:
        logger.error("Failed to parse KL8 text: %s", e)
        return None

    # Normalize and sort by date
    if "Date" in df.columns:
        df = df.sort_values("Date").reset_index(drop=True)

    # Currency-like columns to ints
    for col in ["本期销售金额", "选十玩法奖池金额"]:
        if col in df.columns:
            df[col] = df[col].map(_to_int_numeral)

    # Save full
    kl8_full = KL8_DIR / "kl8_data.csv"
    df.to_csv(kl8_full, index=False, encoding="utf-8")
    logger.info("KL8 full data saved: %s", kl8_full)

    # Save latest-date subset (Date + k01..k20)
    try:
        latest_date = df["Date"].iloc[-1]
        keep_cols = ["Date"] + [f"k{i:02d}" for i in range(1, 21)]
        latest_df = df[keep_cols]
        latest_path = KL8_DIR / f"kl8_{latest_date}.csv"
        latest_df.to_csv(latest_path, index=False, encoding="utf-8")
        logger.info("KL8 latest-date subset saved: %s", latest_path)
    except Exception as e:
        logger.warning("Failed to save KL8 latest subset: %s", e)

    return df


# -----------------------------
# SSQ
# -----------------------------
def get_ssq_data() -> Optional[pd.DataFrame]:
    """Fetch and save SSQ datasets."""
    url = "https://data.17500.cn/ssq_asc.txt"
    logger.info("Fetching SSQ data from %s", url)
    try:
        text = fetch_text(url)
    except Exception as e:
        logger.error("Failed to fetch SSQ: %s", e)
        return None

    columns: List[str] = [
        "开奖期号", "Date",
        "s1","s2","s3","s4","s5","s6","s7",
        "xs1","xs2","xs3","xs4","xs5","xs6","xs7",
        "投注总额","奖池金额",
        "一等注数","一等金额",
        "二等注数","二等金额",
        "三等注数","三等金额",
        "四等注数","四等金额",
        "五等注数","五等金额",
        "六等注数",
    ]

    try:
        df = pd.read_csv(
            StringIO(text),
            sep=r"\s+",
            header=None,
            names=columns,
            engine="python",
            on_bad_lines="skip",
        )
    except Exception as e:
        logger.error("Failed to parse SSQ text: %s", e)
        return None

    if "Date" in df.columns:
        df = df.sort_values("Date").reset_index(drop=True)

    ssq_full = SSQ_DIR / "ssq_data.csv"
    df.to_csv(ssq_full, index=False, encoding="utf-8")
    logger.info("SSQ full data saved: %s", ssq_full)

    try:
        latest_date = df["Date"].iloc[-1]
        keep_cols = ["Date","s1","s2","s3","s4","s5","s6","s7"]
        latest_df = df[keep_cols]
        latest_path = SSQ_DIR / f"ssq_{latest_date}.csv"
        latest_df.to_csv(latest_path, index=False, encoding="utf-8")
        logger.info("SSQ latest-date subset saved: %s", latest_path)
    except Exception as e:
        logger.warning("Failed to save SSQ latest subset: %s", e)

    return df


def combine_datasets(datasets: Iterable[Tuple[str, Optional[pd.DataFrame]]]) -> None:
    """Merge available datasets on Date and save a consolidated CSV."""
    required_columns: Dict[str, List[str]] = {
        "ssq": ["Date", "s1", "s2", "s3", "s4", "s5", "s6", "s7"],
        "dlt": ["Date", "d1", "d2", "d3", "d4", "d5", "d6", "d7"],
        "kl8": [
            "Date",
            "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10",
            "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19", "k20",
        ],
    }

    trimmed_sets: Dict[str, pd.DataFrame] = {}
    for name, df in datasets:
        if name not in required_columns:
            logger.warning("Ignoring unknown dataset key '%s' in combined CSV builder.", name)
            continue
        if df is None:
            logger.warning("Skipping %s dataset for combined CSV because it is unavailable.", name)
            continue
        required = required_columns[name]
        missing = [col for col in required if col not in df.columns]
        if missing:
            logger.warning("Skipping %s dataset because it lacks columns: %s", name, ", ".join(missing))
            continue
        subset = df[required].copy()
        subset["Date"] = subset["Date"].astype(str)
        numeric_cols = required[1:]
        for col in numeric_cols:
            subset[col] = pd.to_numeric(subset[col], errors="coerce")
        trimmed_sets[name] = subset

    if not trimmed_sets:
        logger.warning("No datasets available to build the combined CSV.")
        return

    # Collect all distinct dates across available datasets
    all_dates = set()
    for subset in trimmed_sets.values():
        all_dates.update(subset["Date"].dropna().tolist())
    if not all_dates:
        logger.warning("No valid dates found to build the combined CSV.")
        return

    combined = pd.DataFrame({"Date": sorted(all_dates)})

    for name in ["ssq", "dlt", "kl8"]:
        if name not in trimmed_sets:
            logger.warning("%s dataset missing from combined CSV; columns will remain empty.", name)
            continue
        combined = combined.merge(trimmed_sets[name], on="Date", how="left")

    target_columns = [
        "Date",
        "s1", "s2", "s3", "s4", "s5", "s6", "s7",
        "d1", "d2", "d3", "d4", "d5", "d6", "d7",
        "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10",
        "k11", "k12", "k13", "k14", "k15", "k16", "k17", "k18", "k19", "k20",
    ]

    missing_target_cols = [col for col in target_columns if col not in combined.columns]
    for col in missing_target_cols:
        combined[col] = pd.NA

    combined = combined[target_columns].sort_values("Date").reset_index(drop=True)

    numeric_cols = target_columns[1:]
    for col in numeric_cols:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
        combined[col] = combined[col].where(combined[col] > 0)
        combined[col] = combined[col].astype("Int64")

    latest_ts = pd.to_datetime(combined["Date"], errors="coerce").max()
    if pd.isna(latest_ts):
        latest_str = datetime.now().strftime("%Y-%m-%d")
        logger.warning(
            "No valid dates found after combining datasets; falling back to current date %s for filename.",
            latest_str,
        )
    else:
        latest_str = latest_ts.date().isoformat()
    combined_path = DATA_DIR / f"lottery_combined_{latest_str}.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8")
    logger.info("Combined dataset saved: %s", combined_path)


# -----------------------------
# Entrypoint
# -----------------------------
def main():
    logger.info("Output root: %s", DATA_DIR)
    dlt_df = get_dlt_data()
    kl8_df = get_kl8_data()
    ssq_df = get_ssq_data()
    combine_datasets([
        ("dlt", dlt_df),
        ("kl8", kl8_df),
        ("ssq", ssq_df),
    ])
    logger.info("All tasks finished.")

if __name__ == "__main__":
    main()
