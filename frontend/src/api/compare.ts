import { post } from './index'
import type { CompareRequest, CompareResponseData } from '@/types'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

/**
 * 批量对比：对同一期做 times 次滚动预测，返回逐次命中记录。
 * 服务端保证每条记录带真实期号（issue），前端不再按轮次造假期号。
 */
export const executeBatchComparison = (
  data: CompareRequest,
  opts: CallOptions = {}
) =>
  post<CompareResponseData>('/compare', data, {
    signal: opts.signal,
    timeout: opts.timeout ?? 600_000
  })