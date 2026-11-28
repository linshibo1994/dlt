import { get, post } from './index'
import type {
  AlgorithmInfo,
  PredictionRequest,
  PredictionResponseData,
  RunListItem,
  RunMethodResult,
  RunRecord
} from '@/types'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

/** 所有算法（含 speed / min_periods / supports_backtest 元信息） */
export const getAlgorithms = (opts: CallOptions = {}) =>
  get<AlgorithmInfo[]>('/algorithms', {
    signal: opts.signal,
    timeout: opts.timeout ?? 15_000
  })

/** 单算法预测。默认 180s —— 深度学习首次加载模型可能很慢。 */
export const executePrediction = (
  data: PredictionRequest,
  opts: CallOptions = {}
) =>
  post<PredictionResponseData>('/predict', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 180_000
  })

/**
 * 批量预测：一次请求跑多个算法，服务端落一份 run 记录。
 * 返回的 run_id 就是存证页 /run/:id 的地址。
 */
export const batchPredict = (
  methods: string[],
  params: PredictionRequest,
  opts: CallOptions = {}
) =>
  post<RunRecord>(
    '/predict/batch',
    { methods, params },
    { signal: opts.signal, timeout: opts.timeout ?? 600_000 }
  )

/**
 * 把"前端逐算法并行跑出来的结果"合成一条 run 记录（存证）。
 * 用在浏览器侧编排的运行：每行有真实耗时，可单行重试，整体可取消。
 */
export const saveRun = (
  payload: {
    mode: 'single' | 'compound'
    params: PredictionRequest
    results: RunMethodResult[]
  },
  opts: CallOptions = {}
) => post<RunRecord>('/runs', payload, { signal: opts.signal, timeout: 60_000 })

export const getRuns = (limit = 20, opts: CallOptions = {}) =>
  get<{ items: RunListItem[]; total: number }>('/runs', {
    params: { limit },
    signal: opts.signal
  })

export const getRun = (runId: string, opts: CallOptions = {}) =>
  get<RunRecord>(`/runs/${encodeURIComponent(runId)}`, { signal: opts.signal })

export const getPredictionHistory = (
  page = 1,
  pageSize = 20,
  opts: CallOptions = {}
) =>
  get<{
    items: unknown[]
    total: number
    page: number
    page_size: number
  }>('/predict/history', {
    params: { page, page_size: pageSize },
    signal: opts.signal
  })