import { post } from './index'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

export interface AnalysisParams {
  periods: number
}

export interface FrequencyResult {
  front_frequency: Record<string, number>
  back_frequency: Record<string, number>
}

export interface HotColdResult {
  front_hot: number[]
  front_cold: number[]
  back_hot: number[]
  back_cold: number[]
}

export interface TrendPoint {
  issue: string
  date?: string
  front: number[]
  back: number[]
}

export interface TrendResult {
  front_trend: TrendPoint[]
  back_trend: TrendPoint[]
}

export interface MissingResult {
  front_missing: Record<string, number>
  back_missing: Record<string, number>
}

export const getFrequencyAnalysis = (
  data: AnalysisParams,
  opts: CallOptions = {}
) =>
  post<FrequencyResult>('/analysis/frequency', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 60_000
  })

export const getHotColdAnalysis = (
  data: AnalysisParams,
  opts: CallOptions = {}
) =>
  post<HotColdResult>('/analysis/hot-cold', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 60_000
  })

export const getTrendAnalysis = (
  data: AnalysisParams,
  opts: CallOptions = {}
) =>
  post<TrendResult>('/analysis/trend', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 60_000
  })

export const getMissingAnalysis = (
  data: AnalysisParams,
  opts: CallOptions = {}
) =>
  post<MissingResult>('/analysis/missing', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 60_000
  })