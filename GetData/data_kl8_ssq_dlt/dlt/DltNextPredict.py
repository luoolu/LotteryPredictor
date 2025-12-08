#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2/4/25
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : kl8Nextpredict.py
# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
示例说明：
1. 读取 CSV 文件，文件中第一列为日期（格式如：2020-10-28），后续20列 k01-k20 为 1-80 之间的正整数。
2. 计算每个号码的出现频率、遗漏、趋势以及工作日/假日的出现频率。
3. 新增“数字组合特征”：统计历史上各号码两两同时出现的频率，并在预测时对与已选号码组合频率较高的号码给予额外加成。
4. 根据各因子综合打分后，采用顺序加权采样的方式预测下一期（即数据集外）的20个号码。

注意：本代码仅为示例，实际预测效果仅供参考，不代表任何实际规律。
"""

import pandas as pd
import numpy as np
import datetime
import os
import itertools

# 尝试导入 chinese_calendar 库，如果没有则提供简易版实现（默认周一至周五为工作日）
try:
    import chinese_calendar
except ImportError:
    print("没有安装 chinese_calendar，采用简易版判断（周一至周五为工作日）")


    class DummyCalendar:
        @staticmethod
        def is_workday(date):
            return date.weekday() < 5

        @staticmethod
        def is_holiday(date):
            return not DummyCalendar.is_workday(date)


    chinese_calendar = DummyCalendar


def load_data(file_path):
    """
    读取 CSV 数据，并将 Date 列转换为 datetime 类型，按日期排序
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件：{file_path}")
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df


def extract_draws(df):
    """
    从数据中提取每期抽奖的数字列表（假设列名以 k 开头）
    """
    k_columns = [col for col in df.columns if col.startswith('d')]
    draws = []
    for _, row in df.iterrows():
        numbers = [int(row[col]) for col in k_columns]
        draws.append(numbers)
    return draws


def compute_statistics(df, draws):
    """
    计算每个号码（1-80）的统计特征：
      - 出现频率（整体、以及分别在工作日与假日中的频率）
      - 遗漏：距最后一次出现经过的期数（若从未出现，则设为总期数）
      - 趋势：若至少出现过两次，则定义为 (当前遗漏 - 上次遗漏)，正值表示遗漏上升
    """
    total_draws = len(draws)
    # 初始化统计字典
    freq_overall = {i: 0 for i in range(1, 36)}
    last_appearance = {i: -1 for i in range(1, 36)}
    second_last_appearance = {i: -1 for i in range(1, 36)}
    omission = {}
    trend = {}

    # 同时统计工作日与假日的出现频率
    freq_workday = {i: 0 for i in range(1, 81)}
    freq_holiday = {i: 0 for i in range(1, 81)}
    workday_count = 0  # 工作日抽奖次数
    holiday_count = 0  # 假日抽奖次数

    # 遍历每一期数据（假设 df 中的顺序与 draws 一一对应）
    for idx, row in df.iterrows():
        date = row['Date']
        is_work = chinese_calendar.is_workday(date)
        if is_work:
            workday_count += 1
        else:
            holiday_count += 1

        # 获取本期号码（假设列名以 k 开头）
        k_columns = [col for col in df.columns if col.startswith('d')]
        draw_nums = [int(row[col]) for col in k_columns]
        for num in draw_nums:
            freq_overall[num] += 1
            if is_work:
                freq_workday[num] += 1
            else:
                freq_holiday[num] += 1
            # 更新上次和倒数第二次出现的期号
            if last_appearance[num] != -1:
                second_last_appearance[num] = last_appearance[num]
            last_appearance[num] = idx

    # 计算遗漏与趋势
    for i in range(1, 36):
        if last_appearance[i] == -1:
            omission[i] = total_draws
            trend[i] = 0
        else:
            omission[i] = total_draws - 1 - last_appearance[i]  # 距上次出现的期数
            if second_last_appearance[i] != -1:
                gap_previous = last_appearance[i] - second_last_appearance[i]
                gap_current = total_draws - last_appearance[i]
                trend[i] = gap_current - gap_previous
            else:
                trend[i] = 0

    # 将出现次数转换为频率
    freq_overall = {i: freq_overall[i] / total_draws for i in range(1, 36)}
    freq_workday = {i: freq_workday[i] / workday_count if workday_count > 0 else 0 for i in range(1, 81)}
    freq_holiday = {i: freq_holiday[i] / holiday_count if holiday_count > 0 else 0 for i in range(1, 81)}

    return freq_overall, omission, trend, freq_workday, freq_holiday


def compute_pair_frequency(draws):
    """
    计算历史上每对号码同时出现的次数，并归一化为每期的平均共现次数。
    返回一个 80x80 的矩阵（下标0对应号码1，下标79对应号码80）。
    """
    pair_matrix = np.zeros((35, 35))
    for draw in draws:
        # 对每一期中所有两两组合计数
        for a, b in itertools.combinations(draw, 2):
            # 注意号码范围为 1-80，转换为下标 0-79
            pair_matrix[a - 1, b - 1] += 1
            pair_matrix[b - 1, a - 1] += 1
    pair_matrix_norm = pair_matrix / len(draws)  # 平均每期的共现次数
    return pair_matrix_norm


def predict_next_day_numbers(df, draws):
    """
    根据统计特征对1-80的每个号码打分，并结合数字组合特征，
    采用顺序加权采样的方式选出20个号码作为预测结果。

    因子说明：
      1. 遗漏：长时间未出现的号码更应“补出”；
      2. 整体出现频率：出现次数较低的号码可能更有机会（倒归一化）；
      3. 趋势：若近期遗漏值较高则可能持续未出现；
      4. 工作日/假日：参考该日类型的历史出现情况（倒归一化）；
      5. 数字组合特征：在选择过程中，对与已选号码历史共现频率较高的号码给予额外加成。
    """
    total_draws = len(draws)
    freq_overall, omission, trend, freq_workday, freq_holiday = compute_statistics(df, draws)

    # 下一期日期（取最后一期日期的次日）及日子类型
    last_date = df['Date'].max()
    next_date = last_date + datetime.timedelta(days=1)
    is_next_workday = chinese_calendar.is_workday(next_date)

    # 权重参数（可调）
    omission_weight = 1.0
    frequency_weight = 1.0
    trend_weight = 0.5
    daytype_weight = 1.0
    combo_weight = 0.5  # 新增：数字组合特征的权重

    # 计算每个号码的基础得分（各因子归一化后线性叠加）
    # 先提取各因子原始值列表以便归一化
    omission_vals = np.array(list(omission.values()))
    freq_vals = np.array(list(freq_overall.values()))
    trend_vals = np.array(list(trend.values()))

    min_om, max_om = omission_vals.min(), omission_vals.max()
    min_freq, max_freq = freq_vals.min(), freq_vals.max()
    min_trend, max_trend = trend_vals.min(), trend_vals.max()

    base_scores = {}
    for i in range(1, 36):
        # 归一化遗漏：遗漏越大归一化值越高
        norm_omission = (omission[i] - min_om) / (max_om - min_om) if max_om > min_om else 0
        # 归一化频率（反向）：出现频率越低归一化值越高
        norm_freq = 1 - ((freq_overall[i] - min_freq) / (max_freq - min_freq)) if max_freq > min_freq else 0
        # 归一化趋势：正值说明近期遗漏上升
        norm_trend = (trend[i] - min_trend) / (max_trend - min_trend) if max_trend > min_trend else 0
        # 根据下一期的日子类型，取相应历史频率，同样采用倒归一化思路
        if is_next_workday:
            day_freq = freq_workday[i]
        else:
            day_freq = freq_holiday[i]
        norm_day_freq = 1 - day_freq

        score = (omission_weight * norm_omission +
                 frequency_weight * norm_freq +
                 trend_weight * norm_trend +
                 daytype_weight * norm_day_freq)
        base_scores[i] = score

    # 计算历史数字组合（共现）矩阵（80x80矩阵，下标0对应号码1）
    pair_matrix_norm = compute_pair_frequency(draws)

    # 顺序采样：每次从候选号码中选出一个，
    # 对候选号码增加“组合加成”：即与已选号码历史共现频率之和 * combo_weight
    candidate_numbers = list(range(1, 36))
    selected = []
    for _ in range(8):
        updated_scores = {}
        for i in candidate_numbers:
            # 如果已有选中号码，则计算与这些号码的共现加成
            combo_bonus = 0
            if selected:
                for j in selected:
                    combo_bonus += pair_matrix_norm[i - 1, j - 1]
            updated_scores[i] = base_scores[i] + combo_weight * combo_bonus
        score_array = np.array(list(updated_scores.values()))
        total_score = score_array.sum()
        if total_score == 0:
            probs = np.ones(len(candidate_numbers)) / len(candidate_numbers)
        else:
            probs = score_array / total_score
        # 随机选取一个号码（不放回）
        chosen = np.random.choice(candidate_numbers, p=probs)
        selected.append(chosen)
        candidate_numbers.remove(chosen)

    selected.sort()
    return next_date, np.array(selected)


def main():
    # 假设 CSV 数据文件名为 lottery_data.csv，与脚本位于同一目录
    file_path = '/home/luolu/PycharmProjects/NeuralForecast/Utils/GetData/data/dlt/dlt_2025-01-25.csv'
    try:
        df = load_data(file_path)
    except Exception as e:
        print(f"数据加载失败：{e}")
        return

    draws = extract_draws(df)
    next_date, prediction = predict_next_day_numbers(df, draws)
    print("预测 {} 的号码为：".format(next_date.strftime("%Y-%m-%d")))
    print(prediction)


if __name__ == '__main__':
    main()
