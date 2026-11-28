import { get, post } from './index'
import type {
  DataHistoryPage,
  DataStats,
  DataUpdateResult,
  LotteryResult
} from '@/types'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

export const getLatestData = (opts: CallOptions = {}) =>
  get<LotteryResult>('/data/latest', { signal: opts.signal })

export interface HistoryQuery {
  page?: number
  pageSize?: number
  q?: string
}

/** 历史开奖分页；q 支持期号前缀或日期，服务端过滤全量而非最近 200 期 */
export const getHistoryData = (
  query: HistoryQuery = {},
  opts: CallOptions = {}
) =>
  get<DataHistoryPage>('/data/history', {
    params: {
      page: query.page ?? 1,
      page_size: query.pageSize ?? 50,
      ...(query.q ? { q: query.q } : {})
    },
    signal: opts.signal
  })

export const getDataStats = (opts: CallOptions = {}) =>
  get<DataStats>('/data/stats', { signal: opts.signal })

/** 抓取官方最新数据（真实网络请求，可能耗时；不要假装瞬时完成） */
export const updateLotteryData = (opts: CallOptions = {}) =>
  post<DataUpdateResult>('/data/update', undefined, {
    signal: opts.signal,
    timeout: 120_000
  })