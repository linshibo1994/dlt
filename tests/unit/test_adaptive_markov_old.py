"""2025 年 7 月旧版自适应马尔可夫链的隔离回归测试。"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest


APP_DIR = Path(__file__).resolve().parents[2] / "backend" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from improvements import adaptive_markov_old as legacy


class FakeDataManager:
    """提供与项目 DataManager 相同的旧算法必要接口。"""

    def __init__(self, dataframe):
        self.dataframe = dataframe

    def get_data(self):
        return self.dataframe

    @staticmethod
    def parse_balls(row):
        front = [int(value) for value in str(row["front_balls"]).split(",")]
        back = [int(value) for value in str(row["back_balls"]).split(",")]
        return front, back


class JsonRoundTripCache:
    """模拟真实 JSON 缓存，并记录旧方法访问过的键。"""

    def __init__(self):
        self.values = {}
        self.accessed_keys = []

    def load_cache(self, cache_type, key):
        assert cache_type == "analysis"
        self.accessed_keys.append(key)
        return self.values.get(key)

    def save_cache(self, cache_type, key, value):
        assert cache_type == "analysis"
        self.accessed_keys.append(key)
        self.values[key] = json.loads(json.dumps(value))
        return True


class FakeLogger:
    def __init__(self):
        self.errors = []

    def error(self, message):
        self.errors.append(message)


def make_dataframe():
    """构造按期号降序排列且每期号码可区分的数据。"""
    return pd.DataFrame(
        [
            {"issue": 6, "front_balls": "1,2,3,4,5", "back_balls": "1,2"},
            {"issue": 5, "front_balls": "6,7,8,9,10", "back_balls": "3,4"},
            {"issue": 4, "front_balls": "11,12,13,14,15", "back_balls": "5,6"},
            {"issue": 3, "front_balls": "16,17,18,19,20", "back_balls": "7,8"},
            {"issue": 2, "front_balls": "21,22,23,24,25", "back_balls": "9,10"},
            {"issue": 1, "front_balls": "26,27,28,29,30", "back_balls": "11,12"},
        ]
    )


@pytest.fixture
def isolated_legacy(monkeypatch):
    dataframe = make_dataframe()
    fake_data_manager = FakeDataManager(dataframe)
    fake_cache = JsonRoundTripCache()
    fake_logger = FakeLogger()

    monkeypatch.setattr(legacy, "data_manager", fake_data_manager)
    monkeypatch.setattr(legacy, "cache_manager", fake_cache)
    monkeypatch.setattr(legacy, "logger_manager", fake_logger)
    monkeypatch.setattr(legacy, "_old_markov_analyzer", None)
    monkeypatch.setattr(legacy, "_old_markov_predictor", None)

    return dataframe, fake_cache, fake_logger


@pytest.mark.parametrize("order", [1, 2, 3])
def test_each_order_reproduces_6c52593_transition_model(isolated_legacy, order):
    dataframe, _, _ = isolated_legacy
    analyzer = legacy.AdaptiveMarkovOldAnalyzer()

    result = analyzer.multi_order_markov_analysis(
        periods=len(dataframe), max_order=order
    )
    order_result = legacy._get_order_result(result["orders"], order)

    condition_front = []
    condition_back = []
    for index in range(order):
        front, back = FakeDataManager.parse_balls(dataframe.iloc[index])
        condition_front.extend(front)
        condition_back.extend(back)

    front_key = str(tuple(sorted(condition_front)))
    back_key = str(tuple(sorted(condition_back)))
    expected_front, expected_back = FakeDataManager.parse_balls(
        dataframe.iloc[order]
    )

    assert order_result["front_transition_probs"][front_key] == {
        ball: pytest.approx(0.2) for ball in expected_front
    }
    assert order_result["back_transition_probs"][back_key] == {
        ball: pytest.approx(0.5) for ball in expected_back
    }
    assert order_result["front_stats"] == {
        "total_transitions": (len(dataframe) - order) * 5,
        "unique_states": len(dataframe) - order,
        "avg_transitions_per_state": pytest.approx(5.0),
        "max_probability": pytest.approx(0.2),
        "min_probability": pytest.approx(0.2),
    }
    assert order_result["back_stats"] == {
        "total_transitions": (len(dataframe) - order) * 2,
        "unique_states": len(dataframe) - order,
        "avg_transitions_per_state": pytest.approx(2.0),
        "max_probability": pytest.approx(0.5),
        "min_probability": pytest.approx(0.5),
    }


def test_old_cache_namespace_cannot_collide_with_current_markov(isolated_legacy):
    _, fake_cache, _ = isolated_legacy
    analyzer = legacy.AdaptiveMarkovOldAnalyzer()

    analyzer.multi_order_markov_analysis(periods=6, max_order=3)

    expected = "adaptive_markov_old_multi_order_markov_analysis_6_3"
    assert expected in fake_cache.accessed_keys
    assert all(
        key.startswith("adaptive_markov_old_")
        for key in fake_cache.accessed_keys
    )
    assert "multi_order_markov_analysis_6_3" not in fake_cache.accessed_keys


def test_cold_integer_and_hot_string_order_keys_are_equivalent(
    isolated_legacy, monkeypatch
):
    _, _, _ = isolated_legacy
    predictor = legacy.AdaptiveMarkovOldPredictor()

    monkeypatch.setattr(
        legacy.AdaptiveMarkovOldPredictor,
        "_predict_balls_with_condition_diverse",
        lambda self, transitions, condition, count, maximum, strategy, seed=None: (
            [1, 2, 3, 4, 5] if maximum == 35 else [1, 2]
        ),
    )

    cold = predictor.multi_order_markov_predict(count=2, periods=6, order=2)
    hot = predictor.multi_order_markov_predict(count=2, periods=6, order=2)

    assert cold == hot == [([1, 2, 3, 4, 5], [1, 2])] * 2


def test_order_weights_match_6c52593_formula(isolated_legacy):
    predictor = legacy.AdaptiveMarkovOldPredictor()
    markov_result = {
        "orders": {
            order: {
                "front_stats": {
                    "max_probability": 0.8,
                    "unique_states": 200,
                },
                "back_stats": {
                    "max_probability": 0.6,
                    "unique_states": 200,
                },
            }
            for order in (1, 2, 3)
        }
    }

    weights = predictor._calculate_order_weights(markov_result)

    assert weights == pytest.approx(
        {
            1: 183 / 479,
            2: 153 / 479,
            3: 143 / 479,
        }
    )
    assert sum(weights.values()) == pytest.approx(1.0)


def test_adaptive_fusion_uses_legacy_repeat_and_counter_rules(
    isolated_legacy, monkeypatch
):
    predictor = legacy.AdaptiveMarkovOldPredictor()
    predictor.analyzer = type(
        "StubAnalyzer",
        (),
        {
            "multi_order_markov_analysis": lambda self, periods, max_order: {
                "orders": {
                    1: {},
                    2: {},
                    3: {},
                }
            }
        },
    )()

    monkeypatch.setattr(
        predictor,
        "_calculate_order_weights",
        lambda result: {1: 0.1, 2: 0.4, 3: 0.5},
    )
    order_tickets = {
        1: ([1, 2, 3, 4, 5], [1, 2]),
        2: ([6, 7, 8, 9, 10], [3, 4]),
        3: ([1, 2, 3, 11, 12], [1, 5]),
    }
    monkeypatch.setattr(
        predictor,
        "multi_order_markov_predict",
        lambda count, periods, order: [order_tickets[order]] * count,
    )

    predictions = predictor.adaptive_order_markov_predict(count=1, periods=6)

    assert predictions == [
        {
            "index": 1,
            "front_balls": [1, 2, 3, 11, 12],
            "back_balls": [1, 5],
            "method": "adaptive_markov_old",
            "confidence": 0.85,
            "order_weights": {1: 0.1, 2: 0.4, 3: 0.5},
            "used_orders": [1, 2, 3],
        }
    ]


def test_frequency_fallback_is_self_contained(isolated_legacy):
    predictor = legacy.AdaptiveMarkovOldPredictor()

    result = predictor._legacy_frequency_analysis()

    assert set(result) == {"front_frequency", "back_frequency"}
    assert sum(result["front_frequency"].values()) == 30
    assert sum(result["back_frequency"].values()) == 12

