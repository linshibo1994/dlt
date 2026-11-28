import axios from 'axios'
import type { AxiosInstance, AxiosRequestConfig, AxiosResponse } from 'axios'
import type { ApiResponse } from '@/types'

/**
 * 统一的 API 层。
 * 原则：
 * 1. 任何请求都有超时（默认 20s，预测类单独放宽）。
 * 2. 失败必须抛出可直接展示给用户的中文信息，不再把 axios 原文漏到界面上。
 * 3. 支持 AbortSignal —— 取消按钮必须真的取消。
 */

export class ApiError extends Error {
  status: number | null
  code: string | null
  detail: unknown

  constructor(
    message: string,
    opts: { status?: number | null; code?: string | null; detail?: unknown } = {}
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = opts.status ?? null
    this.code = opts.code ?? null
    this.detail = opts.detail ?? null
  }
}

export const isAbortError = (e: unknown) =>
  e instanceof ApiError
    ? e.code === 'ABORTED'
    : typeof e === 'object' &&
      e !== null &&
      ((e as { name?: string }).name === 'CanceledError' ||
        (e as { name?: string }).name === 'AbortError')

const DEFAULT_TIMEOUT = 20_000

const client: AxiosInstance = axios.create({
  baseURL: import.meta.env.VITE_API_BASE || '/api',
  timeout: DEFAULT_TIMEOUT,
  headers: { 'Content-Type': 'application/json' }
})

/** 把任意异常规范成可直接展示的中文 ApiError（store 里也用得到） */
export function describe(error: unknown): ApiError {
  if (error instanceof ApiError) return error

  const e = error as {
    name?: string
    code?: string
    message?: string
    response?: {
      status?: number
      data?: { message?: string; detail?: unknown }
    }
    config?: AxiosRequestConfig
  }

  if (e?.code === 'ERR_CANCELED' || e?.name === 'CanceledError') {
    return new ApiError('已取消', { code: 'ABORTED' })
  }

  const status = e?.response?.status ?? null
  const serverMessage =
    typeof e?.response?.data?.message === 'string'
      ? e.response.data.message.trim()
      : ''

  if (e?.code === 'ECONNABORTED' || /timeout/i.test(e?.message ?? '')) {
    const seconds = Math.round((e?.config?.timeout ?? DEFAULT_TIMEOUT) / 1000)
    return new ApiError(`等待 ${seconds}s 仍未返回，已放弃这次请求`, {
      code: 'TIMEOUT',
      status
    })
  }

  if (!e?.response) {
    return new ApiError('无法连接后端（请确认 API 服务已在 6000 端口运行）', {
      code: 'NETWORK'
    })
  }

  if (status === 404) {
    return new ApiError(serverMessage || '接口不存在（404），前后端版本可能不一致', {
      status,
      code: 'NOT_FOUND'
    })
  }

  if (status === 422) {
    const detail = e.response.data?.detail
    const first =
      Array.isArray(detail) && detail.length
        ? String(
            (detail[0] as { msg?: string; loc?: unknown[] }).msg ??
              '参数不合法'
          )
        : serverMessage || '参数不合法'
    return new ApiError(`参数校验失败：${first}`, { status, code: 'VALIDATION' })
  }

  if (status && status >= 500) {
    return new ApiError(
      serverMessage || `后端处理失败（HTTP ${status}），请查看服务端日志`,
      { status, code: 'SERVER' }
    )
  }

  return new ApiError(serverMessage || e?.message || '请求失败', {
    status,
    code: 'UNKNOWN'
  })
}

client.interceptors.response.use(
  (response: AxiosResponse) => response,
  (error) => Promise.reject(describe(error))
)

/** GET，返回后端的 data 字段（解包 {success,data,message}） */
export async function get<T>(
  url: string,
  config?: AxiosRequestConfig
): Promise<T> {
  try {
    const res = await client.get<ApiResponse<T>>(url, config)
    return unwrap<T>(res.data)
  } catch (error) {
    throw describe(error)
  }
}

/** POST */
export async function post<T>(
  url: string,
  body?: unknown,
  config?: AxiosRequestConfig
): Promise<T> {
  try {
    const res = await client.post<ApiResponse<T>>(url, body, config)
    return unwrap<T>(res.data)
  } catch (error) {
    throw describe(error)
  }
}

/** DELETE */
export async function del<T>(
  url: string,
  config?: AxiosRequestConfig
): Promise<T> {
  try {
    const res = await client.delete<ApiResponse<T>>(url, config)
    return unwrap<T>(res.data)
  } catch (error) {
    throw describe(error)
  }
}

function unwrap<T>(payload: ApiResponse<T> | T): T {
  if (
    payload &&
    typeof payload === 'object' &&
    'success' in (payload as Record<string, unknown>)
  ) {
    const wrapped = payload as ApiResponse<T>
    if (wrapped.success === false) {
      throw new ApiError(wrapped.message || '后端返回失败', { code: 'FAILED' })
    }
    return wrapped.data
  }
  return payload as T
}

export default client