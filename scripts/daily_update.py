#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KL8 每日自动更新脚本
====================
自动运行预测、生成报告、推送到GitHub

使用方法:
    python scripts/daily_update.py

定时任务 (crontab):
    30 14 * * * cd /home/luolu/PycharmProjects/LotteryPredictor && /home/luolu/anaconda3/bin/python scripts/daily_update.py >> logs/daily_update.log 2>&1
"""

import os
import sys
import subprocess
from datetime import datetime
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 切换到项目根目录 (对cron任务很重要)
os.chdir(PROJECT_ROOT)

import logging

# 设置日志
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / f"daily_update_{datetime.now().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_command(cmd: str, cwd: str = None) -> tuple:
    """运行命令并返回结果"""
    logger.info(f"Running: {cmd}")
    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd or PROJECT_ROOT,
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        logger.error(f"Command failed: {result.stderr}")
    return result.returncode, result.stdout, result.stderr


def update_data():
    """更新最新数据 (如果有数据抓取脚本)"""
    logger.info("=" * 60)
    logger.info("Step 1: Checking for data updates...")

    # 检查是否有数据抓取脚本
    scraper_path = PROJECT_ROOT / "scripts" / "fetch_kl8_data.py"
    if scraper_path.exists():
        code, out, err = run_command(f"python {scraper_path}")
        if code == 0:
            logger.info("Data updated successfully")
        else:
            logger.warning("Data update failed, using existing data")
    else:
        logger.info("No data scraper found, using existing data")


def run_prediction():
    """运行预测"""
    logger.info("=" * 60)
    logger.info("Step 2: Running prediction...")

    today = datetime.now().strftime('%Y%m%d')
    output_dir = PROJECT_ROOT / "results" / "kl8" / today

    # 运行高级预测器
    code = os.system(f"""cd {PROJECT_ROOT} && python -c "
from strategies.advanced_autogluon_predictor import run_full_advanced_experiment
results = run_full_advanced_experiment(
    data_path='data/kl8/kl8_data.csv',
    output_dir='results/kl8/{today}',
    enable_all_features=True,
    time_limit_multiplier=0.5
)
print('Prediction completed!')
" """)

    if code == 0:
        logger.info(f"Prediction completed, results saved to {output_dir}")
        return True
    else:
        logger.error("Prediction failed!")
        return False


def generate_report():
    """生成报告"""
    logger.info("=" * 60)
    logger.info("Step 3: Report generated (included in prediction step)")
    return True


def git_push():
    """推送到GitHub"""
    logger.info("=" * 60)
    logger.info("Step 4: Pushing to GitHub...")

    today = datetime.now().strftime('%Y%m%d')
    today_display = datetime.now().strftime('%Y-%m-%d')

    # Git add
    code, out, err = run_command(f"git add results/kl8/{today}/")
    if code != 0:
        logger.error("Git add failed")
        return False

    # Git commit
    commit_msg = f"chore: daily update {today_display} KL8 prediction report"
    code, out, err = run_command(f'git commit -m "{commit_msg}"')
    if code != 0:
        if "nothing to commit" in err or "nothing to commit" in out:
            logger.info("No changes to commit")
            return True
        logger.error("Git commit failed")
        return False

    # Git push
    code, out, err = run_command("git push origin main")
    if code != 0:
        logger.error("Git push failed")
        return False

    logger.info("Successfully pushed to GitHub!")
    return True


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info(f"KL8 Daily Update - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    # 检查日期范围 (2026-01-18 到 2026-01-22)
    today = datetime.now()
    start_date = datetime(2026, 1, 18)
    end_date = datetime(2026, 1, 22, 23, 59, 59)

    if today < start_date:
        logger.info(f"Not yet in scheduled period. Starts from {start_date.strftime('%Y-%m-%d')}")
        return 0

    if today > end_date:
        logger.info(f"Scheduled period ended on {end_date.strftime('%Y-%m-%d')}")
        logger.info("Please remove the cron job: crontab -e")
        return 0

    try:
        # 1. 更新数据
        update_data()

        # 2. 运行预测
        if not run_prediction():
            logger.error("Prediction failed, aborting...")
            return 1

        # 3. 生成报告 (已包含在预测步骤中)
        generate_report()

        # 4. 推送到GitHub
        if not git_push():
            logger.error("Git push failed!")
            return 1

        logger.info("=" * 60)
        logger.info("Daily update completed successfully!")
        logger.info("=" * 60)
        return 0

    except Exception as e:
        logger.exception(f"Error during daily update: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
