import { get, post } from './index'
import type {
  SseCompleteEvent,
  SseLogEvent,
  SseProgressEvent,
  SseWinningEvent,
  TestingOptions,
  TestingRunParams,
  TestingRunResult
} from '@/types/testing'

export const getTestingOptions = (opts: { signal?: AbortSignal } = {}) =>
  get<TestingOptions>('/testing/options', { signal: opts.signal, timeout: 15_000 })

export interface TestingStreamHandlers {
  onLog?: (event: SseLogEvent) => void
  onProgress?: (event: SseProgressEvent) => void
  onWinning?: (event: SseWinningEvent) => void
  onComplete?: (event: SseCompleteEvent) => void
  onError?: (message: string) => void
}

function buildQuery(data: TestingRunParams): string {
  const params = new URLSearchParams()
  params.set('methods', data.methods.join(','))
  params.set('strategy', data.strategy)
  params.set('target_prize', data.target_prize)
  params.set('periods_start', String(data.periods_start))
  params.set('periods_end', String(data.periods_end))
  params.set('count_start', String(data.count_start))
  params.set('count_end', String(data.count_end))
  params.set('max_tests', String(data.max_tests))
  params.set('parallel', String(data.parallel))
  params.set('workers', String(data.workers))
  if (typeof data.seed === 'number' && Number.isFinite(data.seed)) {
    params.set('seed', String(data.seed))
  }
  if (data.target_issue) params.set('target_issue', data.target_issue)
  if (typeof data.progressive_step === 'number') {
    params.set('progressive_step', String(data.progressive_step))
  }
  if (typeof data.timeout_seconds === 'number') {
    params.set('timeout_seconds', String(data.timeout_seconds))
  }
  if (typeof data.retries === 'number') params.set('retries', String(data.retries))
  return params.toString()
}

/**
 * 实验室真实流式运行：后端用 SSE 推进度，前端把每条事件原样交给调用方。
 * 返回 close() 让页面能真正中断（断开的连接后端会停止推送）。
 */
export function streamTesting(
  data: TestingRunParams,
  handlers: TestingStreamHandlers
): { close: () => void } {
  const source = new EventSource(`/api/testing/stream?${buildQuery(data)}`)

  const parse = <T>(raw: string): T | null => {
    try {
      return JSON.parse(raw) as T
    } catch {
      return null
    }
  }

  source.addEventListener('log', event => {
    const payload = parse<SseLogEvent>((event as MessageEvent).data)
    if (payload) handlers.onLog?.(payload)
  })

  source.addEventListener('progress', event => {
    const payload = parse<SseProgressEvent>((event as MessageEvent).data)
    if (payload) handlers.onProgress?.(payload)
  })

  source.addEventListener('winning', event => {
    const payload = parse<SseWinningEvent>((event as MessageEvent).data)
    if (payload) handlers.onWinning?.(payload)
  })

  source.addEventListener('complete', event => {
    const payload = parse<SseCompleteEvent>((event as MessageEvent).data)
    handlers.onComplete?.(payload ?? { success: true })
    source.close()
  })

  source.onerror = () => {
    // 后端正常结束时也会触发 onerror（连接被关闭），交给页面按状态判断
    handlers.onError?.('流已断开')
    source.close()
  }

  return {
    close: () => source.close()
  }
}

/** 同步运行（无进度），流式不可用时兜底 */
export const runTesting = (data: TestingRunParams, signal?: AbortSignal) =>
  post<TestingRunResult>('/testing/run', data, { signal, timeout: 900_000 })