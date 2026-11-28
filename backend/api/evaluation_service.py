# -*- coding: utf-8 -*-
"""算法战绩服务：真实滚动评测 + 进程内 TTL 缓存。

评测本身完全基于真实历史开奖（见 :mod:`backend.evaluation.rolling`），
本模块只负责：

* 参数裁剪（issues 20..120、methods 去空去重）
* 10 分钟 TTL 的内存缓存（key = methods + issues + seed）
* 把算法 ID 映射为展示名称

缓存只保存"已经真实跑出来的结果"，命中时返回 ``cached=true``，
绝不凭空生成准确率。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.evaluation.rolling import (
    MAX_ISSUES,
    MIN_ISSUES,
    RollingEvaluator,
    clamp_issues,
    normalize_methods,
)

CACHE_TTL_SECONDS = 600


def _algorithm_names() -> Dict[str, str]:
    """算法 ID -> 展示名称（与 /api/algorithms 同源）。"""
    from backend.api.dependencies import ALGORITHM_DEFINITIONS

    return {str(item.get('id')): str(item.get('name') or item.get('id')) for item in ALGORITHM_DEFINITIONS}


class EvaluationService:
    """带 TTL 缓存的真实滚动评测服务。"""

    def __init__(self, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self.ttl_seconds = int(ttl_seconds)
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[Tuple[str, ...], int, Optional[int]], Tuple[float, Dict[str, Any]]] = {}

    # ---------- 内部工具 ----------
    def _prune_locked(self, now: float) -> None:
        expired = [key for key, (expires_at, _) in self._cache.items() if expires_at <= now]
        for key in expired:
            self._cache.pop(key, None)

    def clear_cache(self) -> int:
        """清空评测缓存，返回清除的条目数（供测试/运维使用）。"""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    # ---------- 对外接口 ----------
    def summary(
        self,
        methods: Optional[Sequence[str]] = None,
        issues: int = 60,
        seed: Optional[int] = None,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """执行（或命中缓存的）真实滚动评测。

        返回结构与 ``/api/evaluation/summary`` 的 data 一致。
        """
        method_list = normalize_methods(methods)
        requested_issues = clamp_issues(issues)
        cache_key = (tuple(sorted(method_list)), requested_issues, None if seed is None else int(seed))

        now = time.monotonic()
        if not refresh:
            with self._lock:
                entry = self._cache.get(cache_key)
            if entry and entry[0] > now:
                cached_payload = dict(entry[1])
                cached_payload['cached'] = True
                return cached_payload

        started = time.perf_counter()
        raw = RollingEvaluator().evaluate(
            methods=method_list,
            issues=requested_issues,
            seed=seed,
        )
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))

        names = _algorithm_names()
        method_payload: List[Dict[str, Any]] = []
        for item in raw.get('methods', []):
            payload = dict(item)
            payload['name'] = names.get(str(item.get('method')), str(item.get('method')))
            method_payload.append(payload)

        data: Dict[str, Any] = {
            'issues': int(raw.get('issues', 0)),
            'window': dict(raw.get('window') or {'from': '', 'to': ''}),
            'seed': raw.get('seed'),
            'elapsed_ms': elapsed_ms,
            'cached': False,
            'methods': method_payload,
            'baseline': dict(raw.get('baseline') or {}),
        }

        with self._lock:
            self._cache[cache_key] = (time.monotonic() + self.ttl_seconds, data)
            self._prune_locked(now)

        return dict(data)