# -*- coding: utf-8 -*-
"""真实算法逐期滚动评测（无泄漏、真实开奖比对）。

评测思路：
1. 开奖数据按期号倒序（最新在前）。第 i 期作为"目标期"时，只用
   ``draws[i+1:]``（更早的期）训练，绝不含目标期及未来数据。
2. 预测时把全局 ``data_manager`` 以及所有已实例化预测器/分析器的
   ``self.df`` 临时替换为截断后的 DataFrame，并临时关闭智能缓存，
   避免读取到用全量数据生成的缓存结果。
3. 用 :class:`backend.testing.rules.DltRule` 把预测号码与真实开奖比对，
   统计真实命中数与奖级；任何算法跑不通都返回 ``ok=False``，绝不编造数字。

由于步骤 2 会改动进程级共享状态，整个评测过程持有
``PREDICTION_LOCK``；HTTP 层的单算法预测也取同一把锁，保证不会读到
被截断的数据窗口。
"""

from __future__ import annotations

import logging
import random
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

from backend.testing import DltDataSource, DltRule, PredictionRunner

from .baselines import hypergeometric_baseline

logger = logging.getLogger(__name__)

DEFAULT_METHODS: tuple = ("markov", "frequency", "bayesian")
DEFAULT_ANALYSIS_PERIODS = 200
MIN_ISSUES = 20
MAX_ISSUES = 120
MIN_TRAIN_PERIODS = 50
MAX_CONSECUTIVE_FAILURES = 3
MAX_RECORDED_ERRORS = 5

# 保护"数据窗口"的全局锁：评测与预测互斥
PREDICTION_LOCK = threading.RLock()


def clamp_issues(issues: int) -> int:
    """issues 取值范围 20..120（超出则截断，真实执行期数另行返回）。"""
    try:
        value = int(issues)
    except (TypeError, ValueError):
        return 60
    return max(MIN_ISSUES, min(MAX_ISSUES, value))


def normalize_methods(methods: Optional[Sequence[str]]) -> List[str]:
    """去空、去重并保持顺序；为空时使用默认的三个快算法。"""
    if not methods:
        return list(DEFAULT_METHODS)
    cleaned: List[str] = []
    for item in methods:
        method = str(item).strip()
        if method and method not in cleaned:
            cleaned.append(method)
    return cleaned or list(DEFAULT_METHODS)


def _seed_everything(seed: int) -> None:
    """固定随机种子，让同一 seed 下的评测尽量可复现。"""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2 ** 32))
    except Exception:  # pragma: no cover - numpy 缺失时忽略
        pass


def _restrict_frame(frame, training_draws: Sequence[Dict[str, Any]]):
    """按训练期号集合截断 DataFrame，保留原始顺序。"""
    wanted = {str(draw.get("issue")) for draw in training_draws}
    if "issue" not in frame.columns:
        raise ValueError("数据缺少 issue 列，无法构造无泄漏数据窗口")

    import pandas as pd

    issue_numbers = pd.to_numeric(frame["issue"], errors="coerce")
    wanted_numbers = {int(issue) for issue in wanted if str(issue).isdigit()}
    mask = issue_numbers.isin(wanted_numbers)
    return frame.loc[mask].reset_index(drop=True)


def _iter_df_holders() -> List[Any]:
    """收集所有缓存了 ``self.df`` 的共享对象（数据管理器/预测器/分析器）。"""
    from backend.app.analyzers import analyzer_modules
    from backend.app.core import core_modules
    from backend.app.predictors import predictor_modules

    holders: List[Any] = []
    seen = set()

    def add(candidate: Any) -> None:
        if candidate is None or isinstance(candidate, type):
            return
        if id(candidate) in seen:
            return
        try:
            has_df = hasattr(candidate, "df")
        except Exception:
            return
        if not has_df:
            return
        seen.add(id(candidate))
        holders.append(candidate)

    add(core_modules.data_manager)
    for module in (analyzer_modules, predictor_modules):
        try:
            values = list(vars(module).values())
        except Exception:
            continue
        for value in values:
            add(value)

    # 预测系统里可能还持有独立实例（例如 system.predictors 字典）
    try:
        from backend.api import dependencies as api_dependencies

        system = getattr(api_dependencies, "_SYSTEM_INSTANCE", None)
        predictors = getattr(system, "predictors", None)
        if isinstance(predictors, dict):
            for predictor in predictors.values():
                add(predictor)
    except Exception:
        pass

    return holders


@contextmanager
def data_window(frame) -> Iterator[None]:
    """临时把进程内的历史数据替换为截断窗口，并关闭智能缓存。"""
    from backend.app.core import core_modules
    from backend.app.core.smart_cache_system import smart_cache_manager

    saved_frames = []
    for holder in _iter_df_holders():
        try:
            saved_frames.append((holder, holder.df))
            holder.df = frame
        except Exception:
            continue

    original_load = smart_cache_manager.load_cache
    original_save = smart_cache_manager.save_cache
    smart_cache_manager.load_cache = lambda *args, **kwargs: None
    smart_cache_manager.save_cache = lambda *args, **kwargs: True

    try:
        yield
    finally:
        smart_cache_manager.load_cache = original_load
        smart_cache_manager.save_cache = original_save
        for holder, previous in reversed(saved_frames):
            try:
                holder.df = previous
            except Exception:
                continue


class RollingEvaluator:
    """逐期滚动评测器（复用 backend.testing 的 runner / rule）。"""

    def __init__(
        self,
        data_source: Optional[DltDataSource] = None,
        runner: Optional[PredictionRunner] = None,
        rule: Optional[DltRule] = None,
        analysis_periods: int = DEFAULT_ANALYSIS_PERIODS,
    ) -> None:
        self.data_source = data_source or DltDataSource()
        self.runner = runner or PredictionRunner(
            timeout_seconds=90,
            retries=0,
            prefer_direct=True,
            fallback_subprocess=False,
        )
        self.rule = rule or DltRule()
        self.analysis_periods = int(analysis_periods)
        self._draws: Optional[List[Dict[str, Any]]] = None
        self._frame = None

    # ---------- 数据加载 ----------
    def _load(self):
        if self._draws is None:
            self._draws = self.data_source.load_all()
        if self._frame is None:
            from backend.app.core import core_modules

            self._frame = core_modules.data_manager.get_data()
        if self._frame is None or getattr(self._frame, "empty", True):
            raise RuntimeError("历史数据为空，无法评测")
        return self._draws, self._frame

    # ---------- 对外接口 ----------
    def evaluate(
        self,
        methods: Optional[Sequence[str]] = None,
        issues: int = 60,
        seed: Optional[int] = None,
        analysis_periods: Optional[int] = None,
    ) -> Dict[str, Any]:
        draws, frame = self._load()
        method_list = normalize_methods(methods)
        requested_issues = clamp_issues(issues)

        available = max(0, len(draws) - MIN_TRAIN_PERIODS)
        target_count = min(requested_issues, available)
        targets = list(draws[:target_count])

        window = {
            "from": "",
            "to": "",
        }
        if targets:
            window = {"from": str(targets[-1].get("issue")), "to": str(targets[0].get("issue"))}

        if seed is not None:
            _seed_everything(int(seed))

        window_periods = int(analysis_periods or self.analysis_periods)
        method_results: List[Dict[str, Any]] = []
        for method in method_list:
            method_results.append(
                self._evaluate_method(
                    method=method,
                    draws=draws,
                    frame=frame,
                    targets=targets,
                    seed=seed,
                    analysis_periods=window_periods,
                )
            )

        return {
            "issues": target_count,
            "requested_issues": requested_issues,
            "window": window,
            "seed": seed,
            "methods": method_results,
            "baseline": hypergeometric_baseline(),
        }

    # ---------- 单算法评测 ----------
    def _evaluate_method(
        self,
        method: str,
        draws: Sequence[Dict[str, Any]],
        frame,
        targets: Sequence[Dict[str, Any]],
        seed: Optional[int],
        analysis_periods: int,
    ) -> Dict[str, Any]:
        tested = 0
        attempted = 0
        front_hits_sum = 0
        back_hits_sum = 0
        front_ge3 = 0
        back_ge1 = 0
        prize_any = 0
        elapsed_sum_ms = 0.0
        consecutive_failures = 0
        errors: List[str] = []

        for index, target in enumerate(targets):
            training_draws = list(draws[index + 1:])
            periods = max(MIN_TRAIN_PERIODS, min(analysis_periods, len(training_draws)))

            try:
                window_frame = _restrict_frame(frame, training_draws)
            except Exception as exc:  # pragma: no cover - 数据异常兜底
                errors.append(f"期 {target.get('issue')}: 构造数据窗口失败 ({exc})")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue

            if window_frame.empty:
                errors.append(f"期 {target.get('issue')}: 训练数据为空")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue

            if seed is not None:
                _seed_everything(int(seed) + index)

            started = time.perf_counter()
            try:
                with PREDICTION_LOCK:
                    with data_window(window_frame):
                        run_result = self.runner.run(method=method, periods=periods, count=1)
            except Exception as exc:
                run_result = {"success": False, "error": str(exc)}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            elapsed_sum_ms += elapsed_ms
            attempted += 1

            if not run_result or not run_result.get("success"):
                message = (run_result or {}).get("error") or "预测失败"
                errors.append(f"期 {target.get('issue')}: {message}")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue

            predictions = run_result.get("predictions") or []
            ticket = predictions[0] if predictions else None
            if not ticket:
                errors.append(f"期 {target.get('issue')}: 预测结果为空")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue

            evaluation = self.rule.evaluate(ticket, target)
            if evaluation.get("error"):
                errors.append(f"期 {target.get('issue')}: {evaluation['error']}")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue

            consecutive_failures = 0
            tested += 1
            front_hits = int(evaluation.get("front_matches") or 0)
            back_hits = int(evaluation.get("back_matches") or 0)
            front_hits_sum += front_hits
            back_hits_sum += back_hits
            if front_hits >= 3:
                front_ge3 += 1
            if back_hits >= 1:
                back_ge1 += 1
            if int(evaluation.get("prize_level") or 0) > 0:
                prize_any += 1

        def ratio(count: int) -> float:
            return round(count / tested, 4) if tested else 0.0

        return {
            "method": method,
            "ok": tested > 0,
            "error": None if tested else ("; ".join(errors[:MAX_RECORDED_ERRORS]) or "没有完成任何一期评测"),
            "tested": tested,
            "attempted": attempted,
            "front_avg": round(front_hits_sum / tested, 4) if tested else 0.0,
            "front_ge3_rate": ratio(front_ge3),
            "back_avg": round(back_hits_sum / tested, 4) if tested else 0.0,
            "back_ge1_rate": ratio(back_ge1),
            "prize_any_rate": ratio(prize_any),
            "avg_elapsed_ms": round(elapsed_sum_ms / attempted, 1) if attempted else 0.0,
        }


def evaluate_methods(
    methods: Optional[Sequence[str]] = None,
    issues: int = 60,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """便捷函数：直接返回滚动评测的原始结果。"""
    return RollingEvaluator().evaluate(methods=methods, issues=issues, seed=seed)