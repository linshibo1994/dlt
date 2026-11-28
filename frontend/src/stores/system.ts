import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { checkHealth, getSystemInfo } from '@/api/system'
import type { SystemInfo } from '@/types'

/**
 * 真实系统状态。
 * 规则：这里任何"正常/异常"都必须来自一次真实请求，禁止写死。
 * 请求失败就是离线 —— 这是产品诚实性的底线。
 */
export const useSystemStore = defineStore('system', () => {
  const online = ref<boolean | null>(null) // null = 尚未探测
  const checking = ref(false)
  const latencyMs = ref<number | null>(null)
  const checkedAt = ref<number | null>(null)
  const error = ref<string | null>(null)
  const info = ref<SystemInfo | null>(null)
  const components = ref<Record<string, boolean>>({})

  let timer: ReturnType<typeof setInterval> | null = null

  const statusText = computed(() => {
    if (checking.value && online.value === null) return '正在探测'
    if (online.value === true) return '已连接'
    if (online.value === false) return '未连接'
    return '待探测'
  })

  const freshness = computed(() => {
    if (!checkedAt.value) return null
    const sec = Math.max(0, Math.round((Date.now() - checkedAt.value) / 1000))
    return sec < 60 ? `${sec}s 前` : `${Math.round(sec / 60)}min 前`
  })

  async function probe() {
    if (checking.value) return
    checking.value = true
    const started = performance.now()
    try {
      const res = await checkHealth()
      latencyMs.value = Math.round(performance.now() - started)
      const status = String(res?.status ?? '').toLowerCase()
      // 后端返回 ok；保留 healthy 以兼容旧版本
      online.value = status === 'ok' || status === 'healthy'
      components.value = res?.components ?? {}
      error.value = null
    } catch (e) {
      online.value = false
      latencyMs.value = null
      error.value = e instanceof Error ? e.message : '无法连接后端'
    } finally {
      checkedAt.value = Date.now()
      checking.value = false
    }
  }

  async function loadInfo() {
    try {
      const res = await getSystemInfo()
      info.value = res
    } catch {
      /* 系统信息拿不到不影响主流程，状态条会显示离线 */
    }
  }

  async function refresh() {
    await probe()
    if (online.value) await loadInfo()
  }

  function start(intervalMs = 15000) {
    void refresh()
    stop()
    timer = setInterval(() => void probe(), intervalMs)
  }

  function stop() {
    if (timer) clearInterval(timer)
    timer = null
  }

  return {
    online,
    checking,
    latencyMs,
    checkedAt,
    error,
    info,
    components,
    statusText,
    freshness,
    probe,
    loadInfo,
    refresh,
    start,
    stop
  }
})