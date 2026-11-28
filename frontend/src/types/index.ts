// ============================================================================
// 与后端 backend/api/schemas.py 对齐的类型。
// 约定：后端未提供的能力一律标成 optional，UI 必须自己处理缺失，
// 不允许用兜底常量假装有数据。
// ============================================================================

export interface ApiResponse<T = unknown> {
  success: boolean
  data: T
  message: string
}

export type BallType = 'front' | 'back'

export type MethodCategory =
  | 'basic'
  | 'markov'
  | 'deep'
  | 'ensemble'
  | 'smart'
  | 'compound'

export type AlgorithmSpeed = 'fast' | 'medium' | 'slow'

export interface AlgorithmInfo {
  id: string
  name: string
  description: string
  category: string
  /** 后端历史字段名 */
  support_compound?: boolean
  supports_compound?: boolean
  speed?: AlgorithmSpeed
  min_periods?: number
  needs_training?: boolean
  supports_backtest?: boolean
}

// ---------------------------------------------------------------------------
// 预测
// ---------------------------------------------------------------------------

export interface PredictionRequest {
  method?: string
  count?: number
  periods?: number
  missing_mode?: 'auto' | 'legacy' | 'enhanced'
  compound_mode?: boolean
  front_count?: number
  back_count?: number
  front_dan?: number
  back_dan?: number
  front_tuo?: number
  back_tuo?: number
  analysis_periods?: number
  predict_periods?: number
  strategy?: string
  integration_level?: string
  integration_type?: string
  max_cost?: number
  min_confidence?: number
  acceleration?: string
  cpu_threads?: number
  gpu_device?: number
  gpu_memory_limit?: number
  mixed_precision?: boolean
  batch_size_multiplier?: number
  benchmark_hardware?: boolean
  fallback_enabled?: boolean
  auto_epochs?: boolean
  min_epochs?: number
  max_epochs?: number
  performance_mode?: string
  training_intensity?: number
  [key: string]: unknown
}

export interface PredictionResult {
  front_balls: number[]
  back_balls: number[]
  /** 0–1，不是百分数 */
  confidence?: number | null
  method?: string | null
  details?: Record<string, unknown> | null
}

export interface CompoundCombination {
  front_balls: number[]
  back_balls: number[]
}

export interface CompoundResultModel {
  front_balls: number[]
  back_balls: number[]
  front_count?: number
  back_count?: number
  total_combinations?: number
  total_cost?: number
  confidence?: number | null
  method?: string | null
  analysis_periods?: number
  timestamp?: string
  details?: Record<string, unknown> | null
  combinations?: CompoundCombination[]
}

export interface PredictionResponseData {
  mode: string
  predictions: PredictionResult[]
  compound?: CompoundResultModel | null
  run_id?: string
}

/** 批量预测里单个算法的结果 */
export interface RunMethodResult {
  method: string
  name: string
  ok: boolean
  elapsed_ms: number
  prediction: PredictionResult | null
  /** 组数 > 1 时后端会返回多组；存证时一并保留，避免只存第一组 */
  predictions?: PredictionResult[] | null
  compound: CompoundResultModel | null
  error: string | null
}

/** 一次运行（存证单位） */
export interface RunRecord {
  run_id: string
  created_at: string
  fingerprint: string
  mode: string
  params: Record<string, unknown>
  total_elapsed_ms: number
  results: RunMethodResult[]
}

export interface RunListItem {
  run_id: string
  created_at: string
  fingerprint: string
  methods: string[]
  ok_count: number
  total: number
  total_elapsed_ms: number
}

// ---------------------------------------------------------------------------
// 对比 / 验证
// ---------------------------------------------------------------------------

export interface CompareRequest {
  target_issue: string
  method?: string
  periods?: number
  times?: number
  random_periods?: boolean
  min_periods?: number
  max_periods?: number | null
  export_excel?: boolean
  show_progress?: boolean
}

export interface CompareRecord {
  round_number: number
  /** 真实期号（后端新增字段；旧版本可能缺失） */
  issue?: string
  analysis_periods: number
  predicted_front: number[]
  predicted_back: number[]
  actual_front: number[]
  actual_back: number[]
  front_hits: number
  back_hits: number
  prize_level: number | string
  prize_name?: string
  execution_time: number
  timestamp: string
}

export interface CompareSummary {
  config: Record<string, unknown>
  actual_numbers: Record<string, unknown>
  statistics: Record<string, unknown>
  execution_info: Record<string, unknown>
}

export interface CompareResponseData {
  summary: CompareSummary
  records: CompareRecord[]
}

// ---------------------------------------------------------------------------
// 数据
// ---------------------------------------------------------------------------

export interface PrizeGrade {
  prizeLevelName?: string
  prizeNum?: number
  prizeAmount?: string
  level?: number
  grade?: number
  count?: number
  prize_count?: number
  amount?: number
  prize_amount?: number
}

export interface LotteryResult {
  issue: string
  date: string
  front_balls: number[]
  back_balls: number[]
  sales?: number
  pool_money?: number
  prize_grades?: PrizeGrade[]
}

export interface DataStats {
  total_periods: number
  date_range: { start: string; end: string }
  latest_issue: string | null
  cache?: { cache_dir?: string; total?: number; size_mb?: number }
}

export interface DataHistoryPage {
  total: number
  page: number
  page_size: number
  query?: string
  records: LotteryResult[]
}

export interface DataUpdateResult {
  updated_count: number
  total_periods: number
  latest_issue: string | null
  latest_date: string | null
  source?: string | null
  reason?: string | null
  updated_at?: string | null
  skipped?: boolean
  message?: string
}

// ---------------------------------------------------------------------------
// 系统
// ---------------------------------------------------------------------------

export interface SystemInfo {
  enhanced_available?: boolean
  total_periods?: number
  date_range?: { start: string; end: string }
  cache_dir?: string
  models_dir?: string
  logs_dir?: string
  // 2.0 新增（可能缺失）
  api_version?: string
  algorithm_count?: number
  uptime_seconds?: number
  server_time?: string
  run_records?: number
  data_updated_at?: string | null
  [key: string]: unknown
}

export interface HealthStatus {
  status: 'healthy' | 'unhealthy' | string
  components?: Record<string, boolean>
  timestamp?: string
}

// ---------------------------------------------------------------------------
// 评测（真实回测）
// ---------------------------------------------------------------------------

export interface EvaluationMethodStat {
  method: string
  name: string
  ok: boolean
  error?: string | null
  tested: number
  front_avg: number
  front_ge3_rate: number
  back_avg: number
  back_ge1_rate: number
  prize_any_rate: number
  avg_elapsed_ms: number
}

export interface EvaluationBaseline {
  front_ge3_rate: number
  front_avg: number
  back_ge1_rate: number
  back_avg: number
  note: string
}

export interface EvaluationSummary {
  issues: number
  window: { from: string; to: string }
  seed: number | null
  elapsed_ms: number
  cached: boolean
  methods: EvaluationMethodStat[]
  baseline: EvaluationBaseline
}