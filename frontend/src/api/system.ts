import { del, get } from './index'
import type { HealthStatus, SystemInfo } from '@/types'

interface CallOptions {
  signal?: AbortSignal
  timeout?: number
}

export const getSystemInfo = (opts: CallOptions = {}) =>
  get<SystemInfo>('/system/info', { signal: opts.signal, timeout: 10_000 })

/** 真实健康检查。状态条、离线提示、重试按钮都只依赖它。 */
export const checkHealth = (opts: CallOptions = {}) =>
  get<HealthStatus>('/system/health', { signal: opts.signal, timeout: 5_000 })

/** 清理服务端缓存（不动 data/ 原始数据与日志） */
export const clearServerCache = (opts: CallOptions = {}) =>
  del<{ cleared: number; freed_mb: number }>('/system/cache', {
    signal: opts.signal,
    timeout: 30_000
  })