#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI 服务器 - 对外暴露预测与分析接口"""

from __future__ import annotations

import logging
import os
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.app.core import core_modules as cm
from backend.api.data_update_service import (
    start_daily_update_scheduler_from_env,
    stop_daily_update_scheduler,
    update_latest_lottery_data,
)
from backend.evaluation.rolling import (
    MIN_ISSUES,
    MAX_ISSUES,
    PREDICTION_LOCK,
    clamp_issues,
    normalize_methods,
)
from backend.testing import DltDataSource, DltRule, PredictionRunner, SessionConfig, TestEngine

from . import run_store, schemas
from .evaluation_service import EvaluationService
from .dependencies import (
    ALGORITHM_DEFINITIONS,
    BatchComparisonConfig,
    PredictorService,
    get_advanced_analyzer,
    get_basic_analyzer,
    get_batch_comparison,
    get_cache_manager,
    get_data_manager,
    get_prediction_history_manager,
    get_predictor_system,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DLT Predictor API",
    description="大乐透智能预测系统 REST 接口",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS 配置 - 从环境变量读取允许的来源，生产环境应该配置具体域名
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:80,http://127.0.0.1:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

_predictor_service = PredictorService()

# 服务启动时间（/api/system/info 的 uptime_seconds 真实来源）
_SERVER_STARTED_MONOTONIC = time.monotonic()
_evaluation_service = EvaluationService()

# 算法目录缓存（真实属性推导，见 _get_algorithm_catalog）
_ALGORITHM_CATALOG_CACHE: Optional[List[Dict[str, Any]]] = None

# 批量预测中单个算法的硬超时（秒）
PREDICT_TIMEOUT_SECONDS = 90


@app.on_event("startup")
def start_background_tasks():
    start_daily_update_scheduler_from_env()


@app.on_event("shutdown")
def stop_background_tasks():
    stop_daily_update_scheduler()


def get_predictor_service_instance() -> PredictorService:
    return _predictor_service


def build_response(data: Any = None, message: str = "") -> schemas.ApiResponse:
    return schemas.ApiResponse(success=True, data=data, message=message)


def raise_http_error(message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
    raise HTTPException(status_code=status_code, detail=message)


def _validation_error_message(exc: Exception) -> str:
    """把 pydantic / FastAPI 的校验异常压缩成一行可读中文/英文字段说明。"""
    errors = getattr(exc, 'errors', None)
    if callable(errors):
        try:
            details = errors()
        except Exception:
            details = []
        if details:
            first = details[0] or {}
            location = '.'.join(
                str(part) for part in first.get('loc', ()) if part not in ('body', 'query', 'path')
            )
            message = str(first.get('msg') or '参数错误')
            return f"{location}: {message}" if location else message
    text = str(exc).strip()
    return text.splitlines()[0] if text else '参数错误'


def _tensorflow_available() -> bool:
    """TensorFlow 是否可用（决定深度学习算法能否做滚动回测）。"""
    try:
        import importlib.util

        return importlib.util.find_spec('tensorflow') is not None
    except Exception:  # pragma: no cover - 极端环境下忽略
        return False


def _get_algorithm_catalog() -> List[Dict[str, Any]]:
    """算法列表 + 真实属性推导的元数据（speed/min_periods/needs_training/supports_backtest）。"""
    global _ALGORITHM_CATALOG_CACHE
    if _ALGORITHM_CATALOG_CACHE is not None:
        return _ALGORITHM_CATALOG_CACHE

    from backend.app.core.method_categories import REQUIRES_DEEP_LEARNING

    tf_available = _tensorflow_available()
    catalog: List[Dict[str, Any]] = []
    for definition in ALGORITHM_DEFINITIONS:
        item = dict(definition)
        category = str(item.get('category') or '')
        needs_training = str(item.get('id')) in REQUIRES_DEEP_LEARNING
        if category == '传统统计':
            speed = 'fast'
        elif category == '深度学习':
            speed = 'slow'
        else:
            speed = 'medium'
        item['speed'] = speed
        # 代码层强制 50 <= periods（main.py _validate_predict_args），因此真实下限是 50
        item['min_periods'] = 50
        item['needs_training'] = needs_training
        # 需要训练的模型只有在 TensorFlow 可用时才能真实回测
        item['supports_backtest'] = (not needs_training) or tf_available
        catalog.append(item)

    _ALGORITHM_CATALOG_CACHE = catalog
    return catalog


def _algorithm_name_map() -> Dict[str, str]:
    return {str(item.get('id')): str(item.get('name') or item.get('id')) for item in _get_algorithm_catalog()}


def _data_updated_at(data_manager=None) -> Optional[str]:
    """数据文件的真实 mtime（本地时区 ISO8601），读不到则返回 None。"""
    candidates: List[Path] = []
    try:
        data_file = getattr(cm, 'DATA_FILE', None)
        if data_file:
            candidates.append(Path(str(data_file)))
    except Exception:
        pass
    try:
        manager_file = getattr(data_manager, 'data_file', None)
        if manager_file:
            candidates.append(Path(str(manager_file)))
    except Exception:
        pass

    for path in candidates:
        try:
            if path.is_file():
                return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec='seconds')
        except OSError:
            continue
    return None


def _clear_cache_files() -> tuple[int, float]:
    """清空缓存目录（保留 run_records 存证），返回 (删除文件数, 释放 MB)。"""
    cache_root = Path(get_cache_manager().cache_dir)
    if not cache_root.is_dir():
        return 0, 0.0

    protected = (cache_root / run_store.RUN_RECORDS_DIRNAME).resolve()
    # 预测历史是用户可见记录，不作为普通缓存删除
    protected_files = {'prediction_history.json'}
    cleared = 0
    freed_bytes = 0

    # 先清内存缓存（只清内存，文件由下面的遍历统一删除并计数）
    try:
        from backend.app.core.smart_cache_system import smart_cache_manager

        with smart_cache_manager.cache_lock:
            smart_cache_manager.memory_cache.clear()
    except Exception as exc:  # pragma: no cover - 内存缓存清理失败不影响文件清理
        logger.warning("清理内存缓存失败: %s", exc)

    for current_dir, _dirnames, filenames in os.walk(cache_root):
        current_path = Path(current_dir)
        try:
            resolved_dir = current_path.resolve()
        except OSError:
            continue
        if resolved_dir == protected or protected in resolved_dir.parents:
            continue

        for filename in filenames:
            if filename in protected_files:
                continue
            file_path = current_path / filename
            try:
                resolved = file_path.resolve()
                if resolved == protected or protected in resolved.parents:
                    continue
                if not file_path.is_file():
                    continue
                size = file_path.stat().st_size
                file_path.unlink()
            except OSError as exc:
                logger.warning("清理缓存文件失败 %s: %s", file_path, exc)
                continue
            cleared += 1
            freed_bytes += size

    return cleared, round(freed_bytes / (1024 * 1024), 2)


def _resolve_issue_text(data_manager, target_issue: Optional[str]) -> str:
    """把 target_issue 解析为数据源中的真实期号字符串（禁止用 round_number 顶替）。"""
    if target_issue is None:
        return ''
    raw = str(target_issue).strip()
    if not raw:
        return ''

    try:
        dataset = data_manager.get_data()
    except Exception:
        dataset = None

    if dataset is not None and 'issue' in getattr(dataset, 'columns', []):
        try:
            matched = dataset.loc[dataset['issue'].astype(str).str.strip() == raw]
            if len(matched) > 0:
                return str(matched.iloc[0]['issue'])
        except Exception as exc:  # pragma: no cover - 数据异常时退回原始值
            logger.warning("解析真实期号失败 (target_issue=%s): %s", raw, exc)

    return raw


def _predict_with_timeout(method: str, params: Dict[str, Any], service: PredictorService) -> tuple[Any, int, Optional[str]]:
    """执行单算法预测，超过 PREDICT_TIMEOUT_SECONDS 返回 (None, elapsed, "超时")。"""
    payload = dict(params)
    payload['method'] = method
    box: Dict[str, Any] = {}

    def _target() -> None:
        try:
            with PREDICTION_LOCK:
                box['value'] = service.predict(payload)
        except BaseException as exc:  # noqa: BLE001 - 需要把任何失败转成字符串
            box['error'] = exc

    started = time.perf_counter()
    worker = threading.Thread(target=_target, daemon=True, name=f'predict-{method}')
    worker.start()
    worker.join(PREDICT_TIMEOUT_SECONDS)
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))

    if worker.is_alive():
        return None, elapsed_ms, '超时'
    if 'error' in box:
        exc = box['error']
        return None, elapsed_ms, str(exc) or exc.__class__.__name__
    return box.get('value'), elapsed_ms, None


def _run_record_dict(record: Dict[str, Any]) -> Dict[str, Any]:
    """用 schema 校验并序列化运行存证。"""
    return schemas.RunRecordData(**record).dict()


def _build_testing_engine(request: schemas.TestingRequest, event_callback=None) -> tuple[TestEngine, SessionConfig]:
    runner = PredictionRunner(
        timeout_seconds=request.timeout_seconds,
        retries=request.retries,
        prefer_direct=True,
        fallback_subprocess=True,
    )
    engine = TestEngine(
        rule=DltRule(),
        runner=runner,
        data_source=DltDataSource(),
        results_dir="test_results",
        event_callback=event_callback,
        seed=request.seed,
    )
    cfg = SessionConfig(
        methods=request.methods,
        strategy=request.strategy,
        target_prize=request.target_prize,
        periods_start=request.periods_start,
        periods_end=request.periods_end,
        count_start=request.count_start,
        count_end=request.count_end,
        max_tests=request.max_tests,
        parallel=request.parallel,
        workers=request.workers,
        progressive_step=request.progressive_step,
        target_issue=request.target_issue,
    )
    return engine, cfg


# ==================== 数据接口 ====================

def fetch_prize_info(issue: str) -> Optional[List[Dict[str, Any]]]:
    """从 sporttery.cn 获取奖项信息"""
    try:
        url = (
            "https://webapi.sporttery.cn/gateway/lottery/getHistoryPageListV1.qry?"
            "gameNo=85&provinceId=0&pageSize=1&isVerify=1&pageNo=1"
        )
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data.get('value') and data['value'].get('list'):
            for item in data['value']['list']:
                if str(item.get('lotteryDrawNum')) == issue:
                    prize_list = item.get('prizeLevelList', [])
                    return [
                        {
                            'level': p.get('prizeLevelName'),
                            'count': p.get('prizeNum'),
                            'amount': p.get('prizeAmountStr'),
                        }
                        for p in prize_list
                    ]
        return None
    except Exception as exc:
        logger.warning(f"获取奖项信息失败 (期号: {issue}): {exc}")
        return None


@app.get("/api/data/latest", response_model=schemas.ApiResponse)
def get_latest_data(data_manager=Depends(get_data_manager)):
    df = data_manager.get_data()
    if df is None or len(df) == 0:
        raise_http_error("暂未加载到开奖数据", status.HTTP_503_SERVICE_UNAVAILABLE)

    latest = df.iloc[0]
    front, back = data_manager.parse_balls(latest)
    issue = str(latest.get('issue'))

    record = schemas.DataRecord(
        issue=issue,
        date=str(latest.get('date')),
        front_balls=[int(x) for x in front],
        back_balls=[int(x) for x in back],
        prize_grades=fetch_prize_info(issue),
    )
    return build_response(record.dict(), "获取最新数据成功")


@app.get("/api/data/history", response_model=schemas.ApiResponse)
def get_data_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    q: Optional[str] = Query(None, description="按期号（前缀/包含）或日期过滤，不区分大小写"),
    data_manager=Depends(get_data_manager),
):
    df = data_manager.get_data()
    query_text = (q or '').strip()

    if df is not None and query_text:
        lowered = query_text.lower()
        mask = (
            df['issue'].astype(str).str.lower().str.contains(lowered, regex=False)
            | df['date'].astype(str).str.lower().str.contains(lowered, regex=False)
        )
        df = df.loc[mask]

    total = len(df) if df is not None else 0
    if total == 0:
        return build_response(
            schemas.DataHistoryResponse(
                total=0,
                page=page,
                page_size=page_size,
                records=[],
                query=query_text,
            ).dict()
        )

    start = (page - 1) * page_size
    end = start + page_size
    subset = df.iloc[start:end]

    records: List[schemas.DataRecord] = []
    for _, row in subset.iterrows():
        front, back = data_manager.parse_balls(row)
        records.append(
            schemas.DataRecord(
                issue=str(row.get('issue')),
                date=str(row.get('date')),
                front_balls=[int(x) for x in front],
                back_balls=[int(x) for x in back],
            )
        )

    response = schemas.DataHistoryResponse(
        total=total,
        page=page,
        page_size=page_size,
        records=records,
        query=query_text,
    )
    return build_response(response.dict())


@app.get("/api/data/stats", response_model=schemas.ApiResponse)
def get_data_stats(data_manager=Depends(get_data_manager), cache_manager=Depends(get_cache_manager)):
    stats = data_manager.get_stats() or {}
    cache_info = cache_manager.get_cache_info()

    # 转换 numpy 类型为 Python 原生类型
    total_periods = stats.get('total_periods', 0)
    if hasattr(total_periods, 'item'):
        total_periods = total_periods.item()

    latest_issue = stats.get('latest_issue')
    if latest_issue is not None and hasattr(latest_issue, 'item'):
        latest_issue = latest_issue.item()

    date_range = stats.get('date_range', {})
    # 处理 date_range 中可能的 numpy 类型
    if isinstance(date_range, dict):
        date_range = {k: (v.item() if hasattr(v, 'item') else v) for k, v in date_range.items()}

    # 处理缓存信息（'total' 是一个字典结构）
    cache_total = cache_info.get('total', {})
    if isinstance(cache_total, dict):
        cache_files = cache_total.get('files', 0)
        cache_size_mb = cache_total.get('size_mb', 0.0)
    else:
        cache_files = 0
        cache_size_mb = 0.0

    response = schemas.DataStatsResponse(
        total_periods=int(total_periods) if total_periods else 0,
        date_range=date_range,
        latest_issue=str(latest_issue) if latest_issue else None,
        cache={
            'cache_dir': cache_info.get('cache_dir'),
            'total': int(cache_files) if cache_files else 0,
            'size_mb': float(cache_size_mb) if cache_size_mb else 0.0,
        },
    )
    return build_response(response.dict(), "统计信息获取成功")


@app.post("/api/data/update", response_model=schemas.ApiResponse)
def update_lottery_data(data_manager=Depends(get_data_manager)):
    """更新彩票数据（从官网爬取最新数据）"""
    try:
        result = update_latest_lottery_data(
            data_manager=data_manager,
            source=os.getenv("DLT_AUTO_UPDATE_SOURCE", "zhcw"),
            reason="api",
            blocking=False,
        )
        response = schemas.DataUpdateResponse(**result.to_dict())

        return build_response(response.dict(), result.message)

    except Exception as exc:
        logger.exception("数据更新失败: %s", exc)
        raise_http_error(f"数据更新失败: {str(exc)}", status.HTTP_500_INTERNAL_SERVER_ERROR)


# ==================== 预测接口 ====================

@app.get("/api/algorithms", response_model=schemas.ApiResponse)
def list_algorithms():
    return build_response(_get_algorithm_catalog())


@app.post("/api/predict", response_model=schemas.ApiResponse)
def run_prediction(
    request: schemas.PredictionRequest,
    service: PredictorService = Depends(get_predictor_service_instance),
    history_manager=Depends(get_prediction_history_manager),
):
    # 运行标识（一次调用一个）；单算法结果不落盘，仅 batch 与 POST /api/runs 存证
    run_id = run_store.new_run_id()
    try:
        with PREDICTION_LOCK:
            result = service.predict(request.dict())
    except ValueError as exc:
        raise_http_error(str(exc))
    except Exception as exc:
        logger.exception("预测执行失败: %s", exc)
        raise_http_error("预测执行失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)

    response_data = schemas.PredictionResponseData(
        mode=result.get('mode', 'traditional'),
        predictions=[schemas.PredictionResult(**item) for item in result.get('predictions', [])],
        compound=schemas.CompoundResultModel(**result['compound']) if result.get('compound') else None,
        run_id=run_id,
    )

    history_manager.add_record(
        {
            'timestamp': datetime.utcnow().isoformat(),
            'request': request.dict(),
            'response': response_data.dict(),
        }
    )

    return build_response(response_data.dict(), "预测成功")


@app.get("/api/predict/history", response_model=schemas.ApiResponse)
def get_prediction_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    history_manager=Depends(get_prediction_history_manager),
):
    raw = history_manager.list_records(page, page_size)
    records = [schemas.PredictionHistoryRecord(**item) for item in raw.get('records', [])]
    response = schemas.PaginatedHistory(
        total=raw.get('total', 0),
        page=raw.get('page', page),
        page_size=raw.get('page_size', page_size),
        records=records,
    )
    return build_response(response.dict())


@app.post("/api/predict/batch", response_model=schemas.ApiResponse)
def run_batch_prediction(
    request: schemas.BatchPredictionRequest,
    service: PredictorService = Depends(get_predictor_service_instance),
):
    """按 methods 顺序逐个执行单算法预测，并把整次运行写入 run_records/{run_id}.json。"""
    params = dict(request.params or {})
    params.pop('method', None)
    methods = list(request.methods)

    # 参数只校验一次（算法字段由 methods 决定），避免每个算法重复校验
    try:
        base_request = schemas.PredictionRequest(**{**params, 'method': methods[0]})
    except Exception as exc:
        raise_http_error(f"预测参数不合法: {_validation_error_message(exc)}")

    normalized_params = base_request.dict()
    normalized_params.pop('method', None)
    mode = 'compound' if base_request.compound_mode else 'traditional'
    name_map = _algorithm_name_map()

    started = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for method in methods:
        result, elapsed_ms, error = _predict_with_timeout(method, normalized_params, service)
        prediction = None
        predictions: List[Any] = []
        compound = None
        if error is None and result:
            predictions = list(result.get('predictions') or [])
            prediction = predictions[0] if predictions else None
            compound = result.get('compound')
            if prediction is None and compound is None:
                error = '预测结果为空'
        results.append(
            {
                'method': method,
                'name': name_map.get(method, method),
                'ok': error is None,
                'elapsed_ms': elapsed_ms,
                'prediction': prediction,
                # 整次运行的全部注都存证，prediction 仍保留第一注兼容旧前端
                'predictions': predictions,
                'compound': compound,
                'error': error,
            }
        )

    total_elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    run_id = run_store.new_run_id()
    created_at = run_store.local_now_iso()
    record = run_store.build_run_record(
        run_id=run_id,
        created_at=created_at,
        mode=mode,
        params=normalized_params,
        results=results,
        total_elapsed_ms=total_elapsed_ms,
    )

    try:
        payload = _run_record_dict(record)
        run_store.save_run(record)
    except Exception as exc:
        logger.exception("运行存证写入失败: %s", exc)
        raise_http_error("运行存证写入失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)

    return build_response(payload, "批量预测完成")


@app.post("/api/runs", response_model=schemas.ApiResponse)
def create_run_record(request: schemas.RunSubmissionRequest):
    """前端逐算法跑完后提交结果，合成一条与 batch 同构的运行存证。"""
    name_map = _algorithm_name_map()
    results: List[Dict[str, Any]] = []
    total_elapsed_ms = 0
    for item in request.results:
        data = item.dict()
        if not data.get('name'):
            data['name'] = name_map.get(item.method, item.method)
        results.append(data)
        total_elapsed_ms += int(item.elapsed_ms)

    run_id = run_store.new_run_id()
    created_at = run_store.local_now_iso()
    record = run_store.build_run_record(
        run_id=run_id,
        created_at=created_at,
        mode=request.mode,
        params=dict(request.params or {}),
        results=results,
        total_elapsed_ms=total_elapsed_ms,
    )

    try:
        payload = _run_record_dict(record)
        run_store.save_run(record)
    except Exception as exc:
        logger.exception("运行存证写入失败: %s", exc)
        raise_http_error("运行存证写入失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)

    return build_response(payload, "运行存证已保存")


@app.get("/api/runs/{run_id}", response_model=schemas.ApiResponse)
def get_run_record(run_id: str):
    record = run_store.load_run(run_id)
    if record is None:
        raise_http_error("运行记录不存在", status.HTTP_404_NOT_FOUND)
    return build_response(record)


@app.get("/api/runs", response_model=schemas.ApiResponse)
def list_run_records(limit: int = Query(20, ge=1, le=200)):
    payload = run_store.list_runs(limit=limit)
    response = schemas.RunListResponse(
        items=[schemas.RunSummaryItem(**item) for item in payload.get('items', [])],
        total=int(payload.get('total', 0)),
    )
    return build_response(response.dict())


# ==================== 分析接口 ====================

@app.post("/api/analysis/frequency", response_model=schemas.ApiResponse)
def frequency_analysis(request: schemas.AnalysisRequest, analyzer=Depends(get_basic_analyzer)):
    result = analyzer.frequency_analysis(request.periods)
    return build_response(result)


@app.post("/api/analysis/hot-cold", response_model=schemas.ApiResponse)
def hot_cold_analysis(request: schemas.AnalysisRequest, analyzer=Depends(get_basic_analyzer)):
    result = analyzer.hot_cold_analysis(request.periods)
    return build_response(result)


@app.post("/api/analysis/trend", response_model=schemas.ApiResponse)
def trend_analysis(request: schemas.AnalysisRequest, analyzer=Depends(get_advanced_analyzer)):
    result = analyzer.trend_generation_analysis(request.periods or 500)
    return build_response(result)


@app.post("/api/analysis/missing", response_model=schemas.ApiResponse)
def missing_analysis(request: schemas.AnalysisRequest, analyzer=Depends(get_basic_analyzer)):
    result = analyzer.missing_analysis(request.periods)
    return build_response(result)


# ==================== 对比接口 ====================

@app.post("/api/compare", response_model=schemas.ApiResponse)
def run_comparison(
    request: schemas.CompareRequest,
    manager=Depends(get_batch_comparison),
    data_manager=Depends(get_data_manager),
):
    config = BatchComparisonConfig(
        target_issue=request.target_issue,
        method=request.method,
        analysis_periods=request.periods,
        comparison_times=request.times,
        random_periods=request.random_periods,
        min_random_periods=request.min_periods,
        max_random_periods=request.max_periods,
        export_excel=request.export_excel,
        show_progress=request.show_progress,
    )

    valid, error_msg = config.validate()
    if not valid:
        raise_http_error(error_msg)

    try:
        result = manager.execute(config)
    except Exception as exc:
        logger.exception("批量对比执行失败: %s", exc)
        raise_http_error("批量对比执行失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)

    summary_data = result.get_summary()
    issue_text = _resolve_issue_text(data_manager, request.target_issue)
    if not isinstance(summary_data.get('actual_numbers'), dict):
        summary_data['actual_numbers'] = {}
    summary_data['actual_numbers']['issue'] = issue_text
    if request.export_excel:
        try:
            export_file = result.export_to_excel()
            summary_data.setdefault('execution_info', {})['export_file'] = export_file
        except Exception as exc:
            logger.warning("Excel 导出失败: %s", exc)

    summary = schemas.CompareSummary(**summary_data)
    records = [
        schemas.ComparisonRecord(
            round_number=record.round_number,
            issue=issue_text,
            analysis_periods=record.analysis_periods,
            predicted_front=[int(x) for x in record.predicted_front],
            predicted_back=[int(x) for x in record.predicted_back],
            actual_front=[int(x) for x in record.actual_front],
            actual_back=[int(x) for x in record.actual_back],
            front_hits=record.front_hits,
            back_hits=record.back_hits,
            prize_level=record.prize_level,
            execution_time=record.execution_time,
            timestamp=record.timestamp.isoformat() if hasattr(record, 'timestamp') else str(record.timestamp),
        )
        for record in result.predictions
    ]

    response = schemas.CompareResponseData(summary=summary, records=records)
    return build_response(response.dict(), "批量对比完成")


@app.post("/api/compare/stream")
def run_comparison_stream(
    request: schemas.CompareRequest,
    manager=Depends(get_batch_comparison),
    data_manager=Depends(get_data_manager),
):
    """SSE 流式批量对比，实时推送进度"""
    config = BatchComparisonConfig(
        target_issue=request.target_issue,
        method=request.method,
        analysis_periods=request.periods,
        comparison_times=request.times,
        random_periods=request.random_periods,
        min_random_periods=request.min_periods,
        max_random_periods=request.max_periods,
        export_excel=request.export_excel,
        show_progress=request.show_progress,
    )

    valid, error_msg = config.validate()
    if not valid:
        def error_stream():
            payload = json.dumps({"type": "error", "message": error_msg}, ensure_ascii=False)
            yield f"data: {payload}\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    def event_stream():
        q = queue.Queue()

        def progress_callback(current, total, message):
            event = {"type": "progress", "current": current, "total": total, "message": message}
            q.put(json.dumps(event, ensure_ascii=False))

        def run_comparison():
            try:
                result = manager.execute(config, progress_callback=progress_callback)
                # 构建最终结果
                summary_data = result.get_summary()
                issue_text = _resolve_issue_text(data_manager, request.target_issue)
                if not isinstance(summary_data.get('actual_numbers'), dict):
                    summary_data['actual_numbers'] = {}
                summary_data['actual_numbers']['issue'] = issue_text
                summary = schemas.CompareSummary(**summary_data)
                records = [
                    schemas.ComparisonRecord(
                        round_number=record.round_number,
                        issue=issue_text,
                        analysis_periods=record.analysis_periods,
                        predicted_front=[int(x) for x in record.predicted_front],
                        predicted_back=[int(x) for x in record.predicted_back],
                        actual_front=[int(x) for x in record.actual_front],
                        actual_back=[int(x) for x in record.actual_back],
                        front_hits=record.front_hits,
                        back_hits=record.back_hits,
                        prize_level=record.prize_level,
                        execution_time=record.execution_time,
                        timestamp=record.timestamp.isoformat() if hasattr(record, 'timestamp') else str(record.timestamp),
                    )
                    for record in result.predictions
                ]
                resp = schemas.CompareResponseData(summary=summary, records=records)
                final = {"type": "complete", "data": resp.dict()}
                q.put(json.dumps(final, ensure_ascii=False))
            except Exception as exc:
                logger.exception("批量对比执行失败: %s", exc)
                q.put(json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False))
            finally:
                q.put(None)  # 结束信号

        thread = threading.Thread(target=run_comparison, daemon=True)
        thread.start()

        while True:
            try:
                event = q.get(timeout=120)
                if event is None:
                    break
                yield f"data: {event}\n\n"
            except queue.Empty:
                # 发送心跳保持连接
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ==================== 评测接口 ====================

@app.get("/api/evaluation/summary", response_model=schemas.ApiResponse)
def get_evaluation_summary(
    methods: Optional[str] = Query(None, description="逗号分隔的算法 ID，默认 markov,frequency,bayesian"),
    issues: int = Query(60, ge=MIN_ISSUES, le=MAX_ISSUES),
    seed: Optional[int] = Query(None),
    refresh: bool = Query(False, description="true 时绕过 600s 内存缓存"),
):
    """真实滚动评测：逐期用历史数据预测、再与真实开奖比对，绝不编造准确率。"""
    method_list: Optional[List[str]] = None
    if methods and methods.strip():
        method_list = normalize_methods([item for item in methods.split(',') if item.strip()])
        unknown = [item for item in method_list if item not in schemas.ALGORITHM_IDS]
        if unknown:
            raise_http_error(f"未知算法: {', '.join(unknown)}")

    try:
        payload = _evaluation_service.summary(
            methods=method_list,
            issues=issues,
            seed=seed,
            refresh=refresh,
        )
    except Exception as exc:
        logger.exception("算法评测失败: %s", exc)
        raise_http_error("算法评测执行失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)

    try:
        response = schemas.EvaluationSummaryResponse(
            issues=int(payload.get('issues', 0)),
            window=schemas.EvaluationWindow(**payload.get('window', {'from': '', 'to': ''})),
            seed=payload.get('seed'),
            elapsed_ms=int(payload.get('elapsed_ms', 0)),
            cached=bool(payload.get('cached')),
            methods=[schemas.EvaluationMethodSummary(**item) for item in payload.get('methods', [])],
            baseline=schemas.EvaluationBaseline(**payload.get('baseline', {})),
        )
    except Exception as exc:
        logger.exception("算法评测结果序列化失败: %s", exc)
        raise_http_error("算法评测结果序列化失败", status.HTTP_500_INTERNAL_SERVER_ERROR)

    return build_response(response.dict(by_alias=True))


# ==================== 测试系统接口 ====================

@app.get("/api/testing/options", response_model=schemas.ApiResponse)
def get_testing_options():
    methods = [
        {"id": item["id"], "name": item["name"], "category": item["category"]}
        for item in ALGORITHM_DEFINITIONS
    ]
    target_prizes = DltRule().list_target_prizes()
    return build_response({
        "methods": methods,
        "target_prizes": target_prizes,
    })


@app.post("/api/testing/run", response_model=schemas.ApiResponse)
def run_testing(request: schemas.TestingRequest):
    try:
        engine, cfg = _build_testing_engine(request)
        summary = engine.run_session(cfg)
        summary["tested_methods"] = cfg.methods
        summary["successful_methods"] = [
            item["method"] for item in summary.get("method_outcomes", []) if item.get("hit_target")
        ]
        return build_response(summary, "测试执行完成")
    except ValueError as exc:
        raise_http_error(str(exc))
    except Exception as exc:
        logger.exception("测试系统执行失败: %s", exc)
        raise_http_error("测试系统执行失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)


@app.get("/api/testing/stream")
def run_testing_stream(
    methods: str = Query(..., description="逗号分隔的方法列表"),
    strategy: schemas.TestingStrategyLiteral = Query("random"),
    target_prize: schemas.TestingPrizeLiteral = Query("六等奖"),
    periods_start: int = Query(50, ge=10, le=2748),
    periods_end: int = Query(500, ge=10, le=2748),
    count_start: int = Query(1, ge=1, le=100),
    count_end: int = Query(1, ge=1, le=100),
    max_tests: int = Query(20, ge=1, le=5000),
    parallel: bool = Query(False),
    workers: int = Query(4, ge=1, le=64),
    seed: Optional[int] = Query(None),
    target_issue: Optional[str] = Query(None),
    progressive_step: int = Query(50, ge=1, le=1000),
    timeout_seconds: int = Query(120, ge=10, le=3600),
    retries: int = Query(1, ge=0, le=5),
):
    try:
        method_list = [item.strip() for item in methods.split(",") if item.strip()]
        request = schemas.TestingRequest(
            methods=method_list,
            strategy=strategy,
            target_prize=target_prize,
            periods_start=periods_start,
            periods_end=periods_end,
            count_start=count_start,
            count_end=count_end,
            max_tests=max_tests,
            parallel=parallel,
            workers=workers,
            seed=seed,
            target_issue=target_issue,
            progressive_step=progressive_step,
            timeout_seconds=timeout_seconds,
            retries=retries,
        )
    except Exception as exc:
        def error_stream():
            payload = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error_event\ndata: {payload}\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    def event_stream():
        q = queue.Queue()

        def callback(event_type: str, payload: Dict[str, Any]):
            if event_type == "complete":
                payload = dict(payload)
                payload["tested_methods"] = request.methods
                payload["successful_methods"] = [
                    item["method"] for item in payload.get("method_outcomes", []) if item.get("hit_target")
                ]
            q.put({"type": event_type, "data": payload})

        def run_task():
            try:
                engine, cfg = _build_testing_engine(request, event_callback=callback)
                engine.run_session(cfg)
            except Exception as exc:
                logger.exception("测试系统流式执行失败: %s", exc)
                q.put({"type": "error_event", "data": {"message": str(exc)}})
            finally:
                q.put(None)

        thread = threading.Thread(target=run_task, daemon=True)
        thread.start()

        while True:
            try:
                event = q.get(timeout=120)
                if event is None:
                    break
                event_type = event.get("type", "message")
                event_data = json.dumps(event.get("data", {}), ensure_ascii=False)
                yield f"event: {event_type}\ndata: {event_data}\n\n"
            except queue.Empty:
                yield f"event: log\ndata: {json.dumps({'message': 'heartbeat', 'level': 'debug'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ==================== 系统接口 ====================

@app.get("/api/system/info", response_model=schemas.ApiResponse)
def get_system_info():
    system = get_predictor_system()
    data_manager = get_data_manager()
    cache_manager = get_cache_manager()
    stats = data_manager.get_stats() or {}
    info = schemas.SystemInfoResponse(
        enhanced_available=bool(system.enhanced_available),
        total_periods=int(stats.get('total_periods') or 0),
        date_range=stats.get('date_range', {}),
        cache_dir=str(cache_manager.cache_dir),
        models_dir=str(getattr(cm, 'MODELS_DIR', cache_manager.cache_dir)),
        logs_dir=str(getattr(cm, 'LOGS_DIR', cache_manager.cache_dir)),
        api_version="2.0.0",
        algorithm_count=len(ALGORITHM_DEFINITIONS),
        uptime_seconds=int(time.monotonic() - _SERVER_STARTED_MONOTONIC),
        server_time=datetime.now().astimezone().isoformat(timespec='seconds'),
        run_records=run_store.count_runs(),
        data_updated_at=_data_updated_at(data_manager),
    )
    return build_response(info.dict())


@app.delete("/api/system/cache", response_model=schemas.ApiResponse)
def clear_system_cache():
    """只清缓存目录（保留 run_records 存证与 data/ 原始数据、logs/ 日志）。"""
    try:
        cleared, freed_mb = _clear_cache_files()
    except Exception as exc:
        logger.exception("清理缓存失败: %s", exc)
        raise_http_error("清理缓存失败，请检查日志", status.HTTP_500_INTERNAL_SERVER_ERROR)
    return build_response({"cleared": cleared, "freed_mb": freed_mb}, f"已清理 {cleared} 个缓存文件")


@app.get("/api/system/health", response_model=schemas.ApiResponse)
def health_check():
    data_manager = get_data_manager()
    cache_manager = get_cache_manager()
    system = get_predictor_system()

    dataset = data_manager.get_data()
    data_ok = dataset is not None and len(dataset) > 0
    cache_ok = cache_manager is not None
    predictor_ok = system is not None

    components = {
        'data_loaded': data_ok,
        'cache_ready': cache_ok,
        'predictor_ready': predictor_ok,
    }
    status_text = 'ok' if all(components.values()) else 'degraded'
    response = schemas.HealthStatusResponse(status=status_text, components=components)
    return build_response(response.dict())


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(_, exc: RequestValidationError):
    payload = schemas.ApiResponse(success=False, data=None, message=_validation_error_message(exc))
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload.dict())


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException):
    payload = schemas.ApiResponse(success=False, data=None, message=str(exc.detail))
    return JSONResponse(status_code=exc.status_code, content=payload.dict())


@app.exception_handler(Exception)
async def generic_exception_handler(_, exc: Exception):
    logger.exception("服务器异常: %s", exc)
    payload = schemas.ApiResponse(success=False, data=None, message="服务器内部错误")
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=payload.dict())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api.server:app", host="0.0.0.0", port=6000, reload=False)
