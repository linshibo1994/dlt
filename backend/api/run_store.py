# -*- coding: utf-8 -*-
"""预测运行存证（run records）的生成、落盘与读取。

所有运行记录统一写入缓存目录下的 ``run_records/`` 子目录，
文件名为 ``{run_id}.json``，内容与 API 返回的 RunRecord 完全一致。

设计约束（防止"假数据"）：
- ``run_id`` 与 ``fingerprint`` 只在这里生成，`/api/predict/batch`
  与 `POST /api/runs` 复用同一份实现。
- ``fingerprint`` 覆盖 methods + params + 每个结果的全部号码（含同一算法
  生成的多注），任何一项被改动都会导致指纹不一致；版本号写进摘要输入，
  算法升级后旧指纹不会被误当成同一次运行。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

RUN_RECORDS_DIRNAME = "run_records"
# 指纹算法版本：v2 起覆盖一条结果里的全部注（v1 只看第一注）
FINGERPRINT_VERSION = 2
MAX_LIST_LIMIT = 200
_RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")
_WRITE_LOCK = threading.Lock()


def get_run_records_dir() -> Path:
    """返回运行存证目录（缓存目录下的 run_records/，不硬编码路径）。"""
    from backend.app.core import core_modules as core

    directory = Path(core.cache_manager.cache_dir) / RUN_RECORDS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def new_run_id() -> str:
    """生成 16 位十六进制的运行 ID。"""
    return uuid.uuid4().hex[:16]


def local_now_iso() -> str:
    """当前本地时区的 ISO8601 时间（精确到秒，带时区偏移）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_valid_run_id(run_id: str) -> bool:
    return bool(run_id) and _RUN_ID_PATTERN.fullmatch(str(run_id)) is not None


def _to_int_list(values: Iterable[Any]) -> List[int]:
    numbers: List[int] = []
    for value in values or []:
        try:
            numbers.append(int(value))
        except (TypeError, ValueError):
            continue
    return numbers


def _result_ticket(item: Dict[str, Any]) -> Dict[str, Any]:
    """取一条结果实际产生的号码（复式优先 compound，其次 prediction）。"""
    for key in ("prediction", "compound"):
        ticket = item.get(key)
        if isinstance(ticket, dict):
            return ticket
    return {}


def _result_tickets(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """取一条结果实际产生的全部号码。

    单式多注时结果带 ``predictions``（一次运行的所有注）；旧记录或复式
    只有 ``prediction`` / ``compound`` 单张票，退化成一张。
    """
    predictions = item.get("predictions")
    if isinstance(predictions, list):
        tickets = [ticket for ticket in predictions if isinstance(ticket, dict)]
        if tickets:
            return tickets
    single = _result_ticket(item)
    return [single] if single else []


def compute_fingerprint(
    methods: Sequence[str],
    params: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
) -> str:
    """对 methods + params + 全部结果号码做 sha256，取前 12 位。"""
    payload = {
        "version": FINGERPRINT_VERSION,
        "methods": [str(method) for method in methods],
        "params": params or {},
        "numbers": [
            {
                "method": item.get("method"),
                "tickets": [
                    {
                        "front": _to_int_list(ticket.get("front_balls") or []),
                        "back": _to_int_list(ticket.get("back_balls") or []),
                    }
                    for ticket in _result_tickets(item)
                ],
            }
            for item in results
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def build_run_record(
    *,
    run_id: str,
    created_at: str,
    mode: str,
    params: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    total_elapsed_ms: int,
) -> Dict[str, Any]:
    """构造与 API 契约一致的 RunRecord 字典。"""
    methods = [str(item.get("method")) for item in results]
    return {
        "run_id": run_id,
        "created_at": created_at,
        "fingerprint": compute_fingerprint(methods, params, results),
        "mode": mode,
        "params": params,
        "total_elapsed_ms": int(total_elapsed_ms),
        "results": list(results),
    }


def save_run(record: Dict[str, Any]) -> Path:
    """原子写入 run_records/{run_id}.json，返回文件路径。"""
    run_id = record.get("run_id")
    if not is_valid_run_id(run_id):
        raise ValueError(f"非法的 run_id: {run_id!r}")

    directory = get_run_records_dir()
    target = directory / f"{run_id}.json"
    payload = json.dumps(record, ensure_ascii=False, indent=2, default=str)

    with _WRITE_LOCK:
        fd, temp_path = tempfile.mkstemp(prefix=f".{run_id}.", suffix=".tmp", dir=str(directory))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temp_path, target)
        except Exception:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
    return target


def load_run(run_id: str) -> Optional[Dict[str, Any]]:
    """读取一条运行记录；不存在或损坏时返回 None。"""
    if not is_valid_run_id(run_id):
        return None
    path = get_run_records_dir() / f"{run_id}.json"
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("run_id") != run_id:
        return None
    return data


def _iter_record_files() -> List[Path]:
    directory = get_run_records_dir()
    files: List[Path] = []
    for entry in directory.iterdir():
        if not entry.is_file() or entry.suffix != ".json":
            continue
        if is_valid_run_id(entry.stem):
            files.append(entry)
    return files


def count_runs() -> int:
    """存证目录中的运行记录数量（供 /api/system/info 使用）。"""
    try:
        return len(_iter_record_files())
    except OSError:
        return 0


def _created_at_sort_key(record: Dict[str, Any], path: Path) -> tuple:
    created_at = record.get("created_at")
    if isinstance(created_at, str) and created_at:
        try:
            return (0, datetime.fromisoformat(created_at).timestamp())
        except ValueError:
            pass
    try:
        return (1, path.stat().st_mtime)
    except OSError:
        return (2, 0.0)


def list_runs(limit: int = 20) -> Dict[str, Any]:
    """按 created_at 倒序列出运行摘要。

    ``total`` 是存证目录中的记录总数；``items`` 最多返回
    ``min(limit, 200)`` 条（对应契约中的上限 200）。
    """
    try:
        normalized_limit = int(limit)
    except (TypeError, ValueError):
        normalized_limit = 20
    normalized_limit = max(1, min(normalized_limit, MAX_LIST_LIMIT))

    try:
        files = _iter_record_files()
    except OSError:
        return {"items": [], "total": 0}

    total = len(files)
    if total == 0:
        return {"items": [], "total": 0}

    # 按 mtime 先取最新的一批，避免每次列表都解析全部历史文件。
    files.sort(key=lambda path: path.stat().st_mtime if path.exists() else 0.0, reverse=True)
    candidates = files[: max(normalized_limit * 4, normalized_limit)]

    loaded: List[tuple] = []
    for path in candidates:
        try:
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        loaded.append((_created_at_sort_key(record, path), record))

    loaded.sort(key=lambda item: item[0], reverse=True)

    items: List[Dict[str, Any]] = []
    for _, record in loaded[:normalized_limit]:
        results = record.get("results") or []
        if not isinstance(results, list):
            results = []
        items.append(
            {
                "run_id": record.get("run_id"),
                "created_at": record.get("created_at"),
                "fingerprint": record.get("fingerprint"),
                "methods": [str(item.get("method")) for item in results if isinstance(item, dict)],
                "ok_count": sum(1 for item in results if isinstance(item, dict) and item.get("ok")),
                "total": len(results),
                "total_elapsed_ms": int(record.get("total_elapsed_ms") or 0),
            }
        )
    return {"items": items, "total": total}