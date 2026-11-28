import { get } from './index'
import type { EvaluationSummary } from '@/types'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

export interface EvaluationQuery {
  methods: string[]
  issues?: number
  seed?: number
  refresh?: boolean
}

/**
 * 真实滚动回测（walk-forward）。返回每个算法的命中统计 + 超几何随机基线。
 * 服务端会缓存 10 分钟；refresh=true 强制重算。
 */
export const getEvaluationSummary = (
  query: EvaluationQuery,
  opts: CallOptions = {}
) =>
  get<EvaluationSummary>('/evaluation/summary', {
    params: {
      methods: query.methods.join(','),
      issues: query.issues ?? 60,
      ...(typeof query.seed === 'number' ? { seed: query.seed } : {}),
      ...(query.refresh ? { refresh: true } : {})
    },
    signal: opts.signal,
    timeout: opts.timeout ?? 300_000
  })