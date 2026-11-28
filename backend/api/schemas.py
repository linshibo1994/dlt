#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI 请求与响应模型定义"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, validator

AlgorithmLiteral = Literal[
    'frequency', 'hot_cold', 'missing',
    'markov', 'markov_2nd', 'markov_3rd', 'adaptive_markov', 'markov_custom', 'markov_compound',
    'bayesian', 'ensemble', 'clustering', 'consensus_halving',
    'super', 'adaptive', 'mixed_strategy', 'highly_integrated', 'advanced_integration',
    'nine_models', 'nine_models_compound',
    'compound', 'duplex',
    'lstm', 'transformer', 'gan', 'stacking', 'adaptive_ensemble', 'ultimate_ensemble',
    'enhanced'
]

# 已知算法 ID 集合（由 AlgorithmLiteral 直接导出，避免与 dependencies 循环导入）
ALGORITHM_IDS = frozenset(AlgorithmLiteral.__args__)


class ApiResponse(BaseModel):
    """统一响应格式"""

    success: bool = True
    data: Optional[Any] = None
    message: str = ''


class PaginationParams(BaseModel):
    """分页参数"""

    page: int = Field(1, ge=1)
    page_size: int = Field(50, ge=1, le=200)


class PredictionRequest(BaseModel):
    """预测请求体"""

    method: AlgorithmLiteral = Field('ensemble')
    count: int = Field(1, ge=1, le=100)
    periods: int = Field(500, ge=50, le=2748)
    missing_mode: Optional[Literal['auto', 'legacy', 'enhanced']] = Field('auto')
    # 复式最少 5 个前区号码：前区 5 + 后区 >=3 是合法的后区复式（5+3 共 3 注）。
    front_count: int = Field(8, ge=5, le=15)
    back_count: int = Field(4, ge=3, le=12)
    front_dan: int = Field(2, ge=1, le=5)
    back_dan: int = Field(1, ge=1, le=2)
    front_tuo: int = Field(6, ge=3, le=30)
    back_tuo: int = Field(4, ge=2, le=20)
    analysis_periods: int = Field(300, ge=50, le=2748)
    predict_periods: int = Field(1, ge=1, le=30)
    strategy: str = Field('balanced')
    integration_level: str = Field('ultimate')
    integration_type: str = Field('comprehensive')
    compound_mode: bool = False
    max_cost: int = Field(10000, ge=100)
    # confidence 语义为 0-1（不是 0-100）
    min_confidence: float = Field(0.5, ge=0.0, le=1.0)
    acceleration: str = Field('auto')
    cpu_threads: int = Field(-1, ge=-1)
    gpu_device: int = Field(0, ge=0)
    gpu_memory_limit: Optional[float] = Field(None, gt=0)
    mixed_precision: bool = False
    batch_size_multiplier: float = Field(1.0, gt=0)
    benchmark_hardware: bool = False
    fallback_enabled: bool = True
    auto_epochs: bool = False
    min_epochs: int = Field(10, ge=1)
    max_epochs: int = Field(1000, ge=10)
    performance_mode: str = Field('medium')
    training_intensity: float = Field(1.0, gt=0)

    @validator('max_epochs')
    def validate_epochs(cls, value, values):
        min_epochs = values.get('min_epochs', 10)
        if value < min_epochs:
            raise ValueError('最大训练轮数必须大于最小训练轮数')
        return value


class PredictionResult(BaseModel):
    """预测结果项"""

    front_balls: List[int] = []
    back_balls: List[int] = []
    method: Optional[str] = None
    # 置信度语义：0-1
    confidence: Optional[float] = None
    details: Optional[Dict[str, Any]] = None


class CompoundResultModel(BaseModel):
    """复式预测结果"""

    front_balls: List[int]
    back_balls: List[int]
    front_count: Optional[int] = None
    back_count: Optional[int] = None
    total_combinations: Optional[int] = None
    total_cost: Optional[int] = None
    confidence: Optional[float] = None
    method: Optional[str] = None
    analysis_periods: Optional[int] = None
    timestamp: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    raw: Optional[Any] = None


class PredictionResponseData(BaseModel):
    """预测响应数据"""

    mode: str
    predictions: List[PredictionResult] = []
    compound: Optional[CompoundResultModel] = None
    # 单次调用的运行标识（一次调用一个），不落盘；仅 batch 与 POST /api/runs 落盘存证
    run_id: Optional[str] = None


class BatchPredictionRequest(BaseModel):
    """批量预测请求：methods 按顺序逐个执行，params 为其余预测参数"""

    methods: List[str] = Field(..., min_items=1, max_items=20)
    params: Dict[str, Any] = Field(default_factory=dict)

    @validator('methods')
    def validate_methods(cls, value):
        cleaned: List[str] = []
        for item in value:
            method = str(item).strip()
            if not method:
                raise ValueError('methods 不能包含空方法名')
            if method not in ALGORITHM_IDS:
                raise ValueError(f'未知算法: {method}')
            if method not in cleaned:
                cleaned.append(method)
        if not cleaned:
            raise ValueError('methods 不能为空')
        return cleaned


class RunResultItem(BaseModel):
    """单算法运行结果（batch 与 POST /api/runs 共用）"""

    method: str
    name: str = ''
    ok: bool
    elapsed_ms: int = Field(0, ge=0)
    prediction: Optional[PredictionResult] = None
    # 一次运行提交的全部注（prediction 保留为第一注，兼容旧前端）
    predictions: Optional[List[PredictionResult]] = None
    compound: Optional[CompoundResultModel] = None
    error: Optional[str] = None

    @validator('method')
    def validate_method(cls, value):
        method = str(value).strip()
        if method not in ALGORITHM_IDS:
            raise ValueError(f'未知算法: {method}')
        return method


class RunSubmissionRequest(BaseModel):
    """前端逐算法跑完后提交的存证请求"""

    mode: Literal['single', 'compound']
    params: Dict[str, Any] = Field(default_factory=dict)
    results: List[RunResultItem] = Field(..., min_items=1, max_items=200)

    @validator('results')
    def validate_results(cls, value):
        for item in value:
            if (
                item.ok
                and item.prediction is None
                and item.compound is None
                and not item.predictions
            ):
                raise ValueError(f'算法 {item.method} 标记 ok=true 但没有 prediction/compound/predictions')
        return value


class RunRecordData(BaseModel):
    """运行存证（/api/runs 与 /api/predict/batch 返回同一形状）"""

    run_id: str
    created_at: str
    fingerprint: str
    mode: str
    params: Dict[str, Any]
    total_elapsed_ms: int
    results: List[RunResultItem]


class RunSummaryItem(BaseModel):
    """运行列表摘要项"""

    run_id: str
    created_at: str
    fingerprint: str
    methods: List[str]
    ok_count: int
    total: int
    total_elapsed_ms: int


class RunListResponse(BaseModel):
    """运行列表响应"""

    items: List[RunSummaryItem]
    total: int


class EvaluationWindow(BaseModel):
    """评测窗口（真实期号）"""

    from_: str = Field(..., alias='from')
    to: str

    class Config:
        allow_population_by_field_name = True


class EvaluationBaseline(BaseModel):
    """精确超几何随机基线"""

    front_ge3_rate: float
    front_avg: float
    back_ge1_rate: float
    back_avg: float
    note: str


class EvaluationMethodSummary(BaseModel):
    """单个算法的真实滚动战绩"""

    method: str
    name: str
    ok: bool
    error: Optional[str] = None
    tested: int = 0
    front_avg: float = 0.0
    front_ge3_rate: float = 0.0
    back_avg: float = 0.0
    back_ge1_rate: float = 0.0
    prize_any_rate: float = 0.0
    avg_elapsed_ms: float = 0.0


class EvaluationSummaryResponse(BaseModel):
    """算法战绩响应"""

    issues: int
    window: EvaluationWindow
    seed: Optional[int] = None
    elapsed_ms: int
    cached: bool
    methods: List[EvaluationMethodSummary]
    baseline: EvaluationBaseline


class PredictionHistoryRecord(BaseModel):
    """预测历史记录"""

    timestamp: str
    request: Dict[str, Any]
    response: Dict[str, Any]


class PaginatedHistory(BaseModel):
    """预测历史分页结构"""

    total: int
    page: int
    page_size: int
    records: List[PredictionHistoryRecord]


class AnalysisRequest(BaseModel):
    """分析通用请求"""

    periods: Optional[int] = Field(None, ge=50, le=2748)


class CompareRequest(BaseModel):
    """批量对比请求"""

    target_issue: str = Field(..., min_length=5)
    method: AlgorithmLiteral = Field('markov')
    periods: int = Field(100, ge=50, le=2748)
    times: int = Field(50, ge=1, le=10000)
    random_periods: bool = False
    min_periods: int = Field(20, ge=10, le=2748)
    max_periods: Optional[int] = Field(None, ge=50, le=2748)
    export_excel: bool = False
    show_progress: bool = False


TestingStrategyLiteral = Literal['progressive', 'random']
TestingPrizeLiteral = Literal['一等奖', '二等奖', '三等奖', '四等奖', '五等奖', '六等奖', '七等奖', '八等奖', '九等奖']


class TestingRequest(BaseModel):
    """测试系统请求参数"""

    methods: List[AlgorithmLiteral] = Field(default_factory=list)
    strategy: TestingStrategyLiteral = Field('random')
    target_prize: TestingPrizeLiteral = Field('六等奖')
    periods_start: int = Field(50, ge=10, le=2748)
    periods_end: int = Field(500, ge=10, le=2748)
    count_start: int = Field(1, ge=1, le=100)
    count_end: int = Field(1, ge=1, le=100)
    max_tests: int = Field(20, ge=1, le=5000)
    parallel: bool = Field(False)
    workers: int = Field(4, ge=1, le=64)
    seed: Optional[int] = Field(None)
    target_issue: Optional[str] = Field(None, min_length=5)
    progressive_step: int = Field(50, ge=1, le=1000)
    timeout_seconds: int = Field(120, ge=10, le=3600)
    retries: int = Field(1, ge=0, le=5)

    @validator('methods')
    def validate_methods(cls, value):
        if not value:
            raise ValueError('methods 不能为空')
        return sorted(set(value))

    @validator('periods_end')
    def validate_periods_range(cls, value, values):
        start = values.get('periods_start', 10)
        if value < start:
            raise ValueError('periods_end 必须大于等于 periods_start')
        return value

    @validator('count_end')
    def validate_count_range(cls, value, values):
        start = values.get('count_start', 1)
        if value < start:
            raise ValueError('count_end 必须大于等于 count_start')
        return value


class TestingOptionsResponse(BaseModel):
    """测试系统可选项响应"""

    available_methods: List[str]
    target_prizes: List[str]

class CompareSummary(BaseModel):
    """批量对比摘要"""

    config: Dict[str, Any]
    actual_numbers: Dict[str, Any]
    statistics: Dict[str, Any]
    execution_info: Dict[str, Any]


class ComparisonRecord(BaseModel):
    """单次对比记录"""

    round_number: int
    # 真实开奖期号（来自数据源，禁止用 round_number 顶替）
    issue: str = ''
    analysis_periods: int
    predicted_front: List[int]
    predicted_back: List[int]
    actual_front: List[int]
    actual_back: List[int]
    front_hits: int
    back_hits: int
    prize_level: int
    execution_time: float
    timestamp: str


class CompareResponseData(BaseModel):
    """批量对比响应数据"""

    summary: CompareSummary
    records: List[ComparisonRecord]


class DataRecord(BaseModel):
    """单条开奖数据"""

    issue: str
    date: str
    front_balls: List[int]
    back_balls: List[int]
    prize_grades: Optional[List[Dict[str, Any]]] = None


class DataHistoryResponse(BaseModel):
    """历史数据分页响应"""

    total: int
    page: int
    page_size: int
    # 本次过滤使用的查询串（未传 q 时为空字符串）
    query: str = ''
    records: List[DataRecord]


class DataStatsResponse(BaseModel):
    """数据统计信息"""

    total_periods: int
    date_range: Dict[str, Any]
    latest_issue: Any
    cache: Optional[Dict[str, Any]] = None


class SystemInfoResponse(BaseModel):
    """系统信息"""

    enhanced_available: bool
    total_periods: int
    date_range: Dict[str, Any]
    cache_dir: str
    models_dir: str
    logs_dir: str
    api_version: str = '2.0.0'
    algorithm_count: int = 0
    uptime_seconds: int = 0
    server_time: str = ''
    run_records: int = 0
    # 原始数据文件 mtime（ISO8601）；文件不存在时为 None
    data_updated_at: Optional[str] = None


class HealthStatusResponse(BaseModel):
    """健康检查响应"""

    status: str
    components: Dict[str, bool]


class DataUpdateResponse(BaseModel):
    """数据更新响应"""

    updated_count: int
    total_periods: int
    latest_issue: Optional[str] = None
    latest_date: Optional[str] = None
    source: Optional[str] = None
    reason: Optional[str] = None
    updated_at: Optional[str] = None
    skipped: bool = False
    message: str = ''
