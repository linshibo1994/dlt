#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2025 年 7 月旧版自适应马尔可夫链。

核心算法还原自提交：
6c52593c1adea835eb19662ff80829c34759adb2

本模块完整隔离旧版一至三阶分析、预测和自适应融合，不依赖当前
``improvements.enhanced_markov`` 的实现。为保证新旧方法互不影响，仅做以下
运行时适配：

1. 使用 ``adaptive_markov_old_`` 独立缓存前缀；
2. 同时兼容 JSON 缓存中的字符串阶数键和冷缓存中的整数阶数键；
3. 在本文件内实现旧版所需的全量频率补号，避免调用当前分析器。

除上述隔离适配和方法标识外，状态构建、转移概率、四种选号策略、阶数权重
以及融合规则均保持 6c52593 的实现语义。
"""

import random
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


try:
    from core_modules import cache_manager, data_manager, logger_manager
except ImportError:
    # 支持以包方式导入，且不改变当前项目的模块搜索路径。
    from backend.app.core.core_modules import cache_manager, data_manager, logger_manager


SOURCE_COMMIT = "6c52593c1adea835eb19662ff80829c34759adb2"
LEGACY_CACHE_PREFIX = "adaptive_markov_old_multi_order_markov_analysis"


def _get_order_result(orders: Dict, order: int) -> Optional[Dict]:
    """兼容冷缓存整数键和 JSON 热缓存字符串键。"""
    if order in orders:
        return orders[order]
    order_key = str(order)
    if order_key in orders:
        return orders[order_key]
    return None


class AdaptiveMarkovOldAnalyzer:
    """提交 6c52593 中的旧版多阶马尔可夫分析器。"""

    def __init__(self):
        self.df = data_manager.get_data()
        if self.df is None:
            logger_manager.error("数据未加载")

    def multi_order_markov_analysis(self, periods=500, max_order=3) -> Dict:
        """分析旧版一至三阶马尔可夫链。"""
        if self.df is None:
            return {}

        max_order = min(max(1, max_order), 3)
        cache_key = f"{LEGACY_CACHE_PREFIX}_{periods}_{max_order}"
        cached_result = cache_manager.load_cache("analysis", cache_key)
        if cached_result:
            return cached_result

        # 6c52593 使用 head，数据按期号降序排列，因而保留其逆时间建模语义。
        df_subset = self.df.head(periods)
        result = {
            "orders": {},
            "analysis_periods": periods,
            "max_order": max_order,
        }

        for order in range(1, max_order + 1):
            result["orders"][order] = self._analyze_nth_order_markov(
                df_subset, order
            )

        cache_manager.save_cache("analysis", cache_key, result)
        return result

    def _analyze_nth_order_markov(self, df_subset, order=1) -> Dict:
        """按 6c52593 的连续多期扁平状态构建 n 阶转移概率。"""
        front_transitions = defaultdict(lambda: defaultdict(int))
        back_transitions = defaultdict(lambda: defaultdict(int))

        for index in range(len(df_subset) - order):
            condition_front = []
            condition_back = []

            for offset in range(order):
                front, back = data_manager.parse_balls(
                    df_subset.iloc[index + offset]
                )
                condition_front.extend(front)
                condition_back.extend(back)

            next_front, next_back = data_manager.parse_balls(
                df_subset.iloc[index + order]
            )
            condition_front_tuple = tuple(sorted(condition_front))
            condition_back_tuple = tuple(sorted(condition_back))

            for next_ball in next_front:
                front_transitions[condition_front_tuple][next_ball] += 1
            for next_ball in next_back:
                back_transitions[condition_back_tuple][next_ball] += 1

        front_probs = {}
        for condition, to_dict in front_transitions.items():
            total = sum(to_dict.values())
            if total > 0:
                front_probs[str(condition)] = {
                    to_ball: count / total for to_ball, count in to_dict.items()
                }

        back_probs = {}
        for condition, to_dict in back_transitions.items():
            total = sum(to_dict.values())
            if total > 0:
                back_probs[str(condition)] = {
                    to_ball: count / total for to_ball, count in to_dict.items()
                }

        return {
            "front_transition_probs": front_probs,
            "back_transition_probs": back_probs,
            "front_stats": self._calculate_transition_stats(front_transitions),
            "back_stats": self._calculate_transition_stats(back_transitions),
            "order": order,
        }

    def _calculate_transition_stats(self, transitions) -> Dict:
        """计算旧版状态数量、转移数量及极值概率。"""
        stats = {
            "total_transitions": 0,
            "unique_states": len(transitions),
            "avg_transitions_per_state": 0,
            "max_probability": 0,
            "min_probability": 1.0 if transitions else 0.0,
        }

        for to_dict in transitions.values():
            total = sum(to_dict.values())
            stats["total_transitions"] += total
            if total > 0:
                max_probability = max(to_dict.values()) / total
                min_probability = min(to_dict.values()) / total
                stats["max_probability"] = max(
                    stats["max_probability"], max_probability
                )
                stats["min_probability"] = min(
                    stats["min_probability"], min_probability
                )

        if stats["unique_states"] > 0:
            stats["avg_transitions_per_state"] = (
                stats["total_transitions"] / stats["unique_states"]
            )
        return stats


class AdaptiveMarkovOldPredictor:
    """提交 6c52593 中的旧版多阶及自适应预测器。"""

    def __init__(self):
        self.df = data_manager.get_data()
        self.analyzer = AdaptiveMarkovOldAnalyzer()
        if self.df is None:
            logger_manager.error("数据未加载")

    def multi_order_markov_predict(
        self, count=1, periods=500, order=1
    ) -> List[Tuple[List[int], List[int]]]:
        """使用旧版指定阶数生成号码。"""
        order = min(max(1, order), 3)
        markov_result = self.analyzer.multi_order_markov_analysis(
            periods, max_order=order
        )

        if not markov_result or "orders" not in markov_result:
            logger_manager.error(f"{order}阶马尔可夫分析结果不可用")
            return []

        order_result = _get_order_result(markov_result["orders"], order)
        if order_result is None:
            logger_manager.error(f"{order}阶马尔可夫分析结果不可用")
            return []

        front_transitions = order_result.get("front_transition_probs", {})
        back_transitions = order_result.get("back_transition_probs", {})

        condition_front = []
        condition_back = []
        for index in range(min(order, len(self.df))):
            front, back = data_manager.parse_balls(self.df.iloc[index])
            condition_front.extend(front)
            condition_back.extend(back)

        if not condition_front:
            condition_front = list(range(1, 6))
        if not condition_back:
            condition_back = [1, 2]

        condition_front_str = str(tuple(sorted(condition_front)))
        condition_back_str = str(tuple(sorted(condition_back)))

        predictions = []
        for index in range(count):
            strategy_seed = int(time.time() * 1_000_000) + index * 1000
            front_balls = self._predict_balls_with_condition_diverse(
                front_transitions,
                condition_front_str,
                5,
                35,
                index,
                strategy_seed,
            )
            back_balls = self._predict_balls_with_condition_diverse(
                back_transitions,
                condition_back_str,
                2,
                12,
                index,
                strategy_seed + 500,
            )
            predictions.append((sorted(front_balls), sorted(back_balls)))

        return predictions

    def _predict_balls_with_condition_diverse(
        self,
        transitions,
        condition_str,
        num_balls,
        max_ball,
        strategy_index,
        seed=None,
    ):
        """复刻旧版四种多注选号策略。"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % (2**32))

        balls = []

        # 第一注：从最高概率候选池抽取。
        if strategy_index % 4 == 0 and strategy_index < 4:
            if condition_str in transitions:
                trans_probs = transitions[condition_str]
                sorted_probs = sorted(
                    trans_probs.items(), key=lambda item: item[1], reverse=True
                )
                high_prob_balls = [
                    int(ball) for ball, _ in sorted_probs[: num_balls * 2]
                ]
                if len(high_prob_balls) >= num_balls:
                    balls = random.sample(high_prob_balls, num_balls)
                else:
                    balls = high_prob_balls

        # 第二注：从中段概率候选池抽取。
        elif strategy_index % 4 == 1 and strategy_index < 4:
            if condition_str in transitions:
                trans_probs = transitions[condition_str]
                sorted_probs = sorted(
                    trans_probs.items(), key=lambda item: item[1], reverse=True
                )
                mid_start = len(sorted_probs) // 4
                mid_end = len(sorted_probs) * 3 // 4
                mid_prob_balls = [
                    int(ball) for ball, _ in sorted_probs[mid_start:mid_end]
                ]
                if len(mid_prob_balls) >= num_balls:
                    balls = random.sample(mid_prob_balls, num_balls)
                else:
                    balls = mid_prob_balls

        # 第三注：按当前条件转移概率加权随机。
        elif strategy_index % 4 == 2 and strategy_index < 4:
            if condition_str in transitions:
                trans_probs = transitions[condition_str]
                if trans_probs:
                    ball_list = [int(ball) for ball in trans_probs]
                    prob_list = list(trans_probs.values())
                    total_probability = sum(prob_list)
                    if total_probability > 0:
                        normalized_probs = [
                            probability / total_probability
                            for probability in prob_list
                        ]
                        if len(ball_list) >= num_balls:
                            balls = list(
                                np.random.choice(
                                    ball_list,
                                    size=num_balls,
                                    replace=False,
                                    p=normalized_probs,
                                )
                            )
                        else:
                            balls = ball_list

        # 第四注及以后：汇总全部状态的转移概率后加权随机。
        else:
            random.seed(int(time.time() * 1000) + strategy_index)
            all_probs = {}
            for trans_probs in transitions.values():
                for ball, probability in trans_probs.items():
                    ball_int = int(ball)
                    all_probs[ball_int] = (
                        all_probs.get(ball_int, 0) + probability
                    )

            if all_probs:
                ball_list = list(all_probs)
                prob_list = list(all_probs.values())
                total_probability = sum(prob_list)
                if total_probability > 0:
                    normalized_probs = [
                        probability / total_probability
                        for probability in prob_list
                    ]
                    if len(ball_list) >= num_balls:
                        balls = list(
                            np.random.choice(
                                ball_list,
                                size=num_balls,
                                replace=False,
                                p=normalized_probs,
                            )
                        )
                    else:
                        balls = ball_list

        if len(balls) < num_balls:
            frequency_analysis = self._legacy_frequency_analysis()
            frequency_dict = (
                frequency_analysis["front_frequency"]
                if max_ball == 35
                else frequency_analysis["back_frequency"]
            )
            sorted_frequency = sorted(
                frequency_dict.items(), key=lambda item: item[1], reverse=True
            )
            for ball, _ in sorted_frequency:
                if len(balls) >= num_balls:
                    break
                ball_int = int(ball)
                if ball_int not in balls:
                    balls.append(ball_int)

        if len(balls) < num_balls:
            remaining = [
                ball for ball in range(1, max_ball + 1) if ball not in balls
            ]
            if remaining:
                needed = num_balls - len(balls)
                balls.extend(random.sample(remaining, min(needed, len(remaining))))

        return balls[:num_balls]

    def _legacy_frequency_analysis(self) -> Dict:
        """提供旧预测链实际消费的全量频率统计。"""
        front_counter = Counter()
        back_counter = Counter()
        if self.df is None:
            return {"front_frequency": {}, "back_frequency": {}}

        for _, row in self.df.iterrows():
            front_balls, back_balls = data_manager.parse_balls(row)
            front_counter.update(front_balls)
            back_counter.update(back_balls)

        return {
            "front_frequency": dict(front_counter.most_common()),
            "back_frequency": dict(back_counter.most_common()),
        }

    def adaptive_order_markov_predict(self, count=1, periods=500) -> List[Dict]:
        """按 6c52593 的权重规则融合旧版一至三阶预测。"""
        markov_result = self.analyzer.multi_order_markov_analysis(
            periods, max_order=3
        )
        if not markov_result or "orders" not in markov_result:
            logger_manager.error("马尔可夫分析结果不可用")
            return []

        order_weights = self._calculate_order_weights(markov_result)
        order_predictions = {}
        for order in range(1, 4):
            if _get_order_result(markov_result["orders"], order) is not None:
                order_predictions[order] = self.multi_order_markov_predict(
                    count, periods, order
                )

        predictions = []
        for index in range(count):
            front_candidates = []
            back_candidates = []

            for order, order_results in order_predictions.items():
                if index < len(order_results):
                    front, back = order_results[index]
                    weight = order_weights.get(order, 0.1)
                    repeat = max(1, int(weight * 10))
                    for _ in range(repeat):
                        front_candidates.extend(front)
                        back_candidates.extend(back)

            front_counter = Counter(front_candidates)
            back_counter = Counter(back_candidates)
            front_balls = [
                ball for ball, _ in front_counter.most_common(5)
            ]
            back_balls = [ball for ball, _ in back_counter.most_common(2)]

            if len(front_balls) < 5 or len(back_balls) < 2:
                frequency_analysis = self._legacy_frequency_analysis()

                if len(front_balls) < 5:
                    sorted_frequency = sorted(
                        frequency_analysis["front_frequency"].items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    for ball, _ in sorted_frequency:
                        if len(front_balls) >= 5:
                            break
                        ball_int = int(ball)
                        if ball_int not in front_balls and 1 <= ball_int <= 35:
                            front_balls.append(ball_int)

                if len(back_balls) < 2:
                    sorted_frequency = sorted(
                        frequency_analysis["back_frequency"].items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    for ball, _ in sorted_frequency:
                        if len(back_balls) >= 2:
                            break
                        ball_int = int(ball)
                        if ball_int not in back_balls and 1 <= ball_int <= 12:
                            back_balls.append(ball_int)

            predictions.append(
                {
                    "index": index + 1,
                    "front_balls": sorted(front_balls),
                    "back_balls": sorted(back_balls),
                    "method": "adaptive_markov_old",
                    "confidence": 0.85,
                    "order_weights": order_weights,
                    "used_orders": list(order_predictions),
                }
            )

        return predictions

    def _calculate_order_weights(self, markov_result) -> Dict[int, float]:
        """复刻旧版三因子阶数权重公式。"""
        weights = {}
        for order, result in markov_result["orders"].items():
            order_int = int(order)
            front_stats = result.get("front_stats", {})
            back_stats = result.get("back_stats", {})

            max_probability_factor = (
                front_stats.get("max_probability", 0)
                + back_stats.get("max_probability", 0)
            ) / 2
            states_factor = (
                front_stats.get("unique_states", 0)
                + back_stats.get("unique_states", 0)
            ) / 2
            states_factor = min(1.0, states_factor / 1000)
            order_factor = 1.0 / order_int

            weights[order_int] = (
                0.5 * max_probability_factor
                + 0.3 * states_factor
                + 0.2 * order_factor
            )

        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {
                order: weight / total_weight
                for order, weight in weights.items()
            }
        return weights


_old_markov_analyzer = None
_old_markov_predictor = None


def get_adaptive_markov_old_analyzer() -> AdaptiveMarkovOldAnalyzer:
    """获取完全独立的旧版分析器单例。"""
    global _old_markov_analyzer
    if _old_markov_analyzer is None:
        _old_markov_analyzer = AdaptiveMarkovOldAnalyzer()
    return _old_markov_analyzer


def get_adaptive_markov_old_predictor() -> AdaptiveMarkovOldPredictor:
    """获取完全独立的旧版预测器单例。"""
    global _old_markov_predictor
    if _old_markov_predictor is None:
        _old_markov_predictor = AdaptiveMarkovOldPredictor()
    return _old_markov_predictor


def adaptive_markov_old(count=1, periods=500) -> List[Dict]:
    """公开的 ``adaptive_markov_old`` 方法入口。"""
    predictor = get_adaptive_markov_old_predictor()
    return predictor.adaptive_order_markov_predict(count=count, periods=periods)


__all__ = [
    "SOURCE_COMMIT",
    "AdaptiveMarkovOldAnalyzer",
    "AdaptiveMarkovOldPredictor",
    "adaptive_markov_old",
    "get_adaptive_markov_old_analyzer",
    "get_adaptive_markov_old_predictor",
]
