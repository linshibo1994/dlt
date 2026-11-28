import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { describe, isAbortError } from '@/api'
import { getAlgorithms, saveRun, executePrediction, getRuns } from '@/api/predict'
import { useSettingsStore } from './settings'
import type {
  AlgorithmInfo,
  PredictionRequest,
  PredictionResult,
  CompoundResultModel,
  RunListItem,
  RunMethodResult,
  RunRecord
} from '@/types'

export type MethodState = 'idle' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

export interface MethodRun {
  method: string
  name: string
  state: MethodState
  elapsedMs: number | null
  startedAt: number | null
  finishedAt: number | null
  error: string | null
  prediction: PredictionResult | null
  predictions: PredictionResult[]
  compound: CompoundResultModel | null
}

export interface RunParams {
  periods: number
  count: number
  mode: 'single' | 'compound'
  frontCount: number
  backCount: number
  missingMode: 'auto' | 'legacy' | 'enhanced'
}

/** 推荐算法：快、稳、结果可解释。用户不改也能一键出号。 */
export const RECOMMENDED_METHODS = ['markov', 'ensemble', 'frequency']

/** 同时最多请求几个算法：后端多为 CPU 计算，3 个已经能打满常见机器。 */
const CONCURRENCY = 3

export const usePredictStore = defineStore('predict', () => {
  const settings = useSettingsStore()

  const algorithms = ref<AlgorithmInfo[]>([])
  const algorithmsLoading = ref(false)
  const algorithmsError = ref<string | null>(null)

  const selected = ref<string[]>(
    settings.state.defaultMethods?.length
      ? [...settings.state.defaultMethods]
      : [...RECOMMENDED_METHODS]
  )
  const params = ref<RunParams>({
    periods: settings.state.defaultPeriods,
    count: settings.state.defaultCount,
    mode: 'single',
    frontCount: 6,
    backCount: 3,
    missingMode: 'auto'
  })

  const rows = ref<Record<string, MethodRun>>({})
  const running = ref(false)
  const startedAt = ref<number | null>(null)
  const finishedAt = ref<number | null>(null)
  const tick = ref(0)

  const run = ref<RunRecord | null>(null)
  const persistError = ref<string | null>(null)
  const saveState = ref<'idle' | 'saving' | 'saved' | 'failed'>('idle')

  const recent = ref<RunListItem[]>([])

  let controllers = new Map<string, AbortController>()
  let ticker: number | null = null

  const selectedAlgorithms = computed(() =>
    algorithms.value.filter((a) => selected.value.includes(a.id))
  )

  const rowList = computed(() =>
    selected.value.map((method) => {
      const info = algorithms.value.find((a) => a.id === method)
      return (
        rows.value[method] || {
          method,
          name: info?.name || method,
          state: 'idle' as MethodState,
          elapsedMs: null,
          startedAt: null,
          finishedAt: null,
          error: null,
          prediction: null,
          predictions: [],
          compound: null
        }
      )
    })
  )

  const doneCount = computed(
    () => rowList.value.filter((r) => r.state === 'done').length
  )
  const failedCount = computed(
    () => rowList.value.filter((r) => r.state === 'failed').length
  )
  const cancelledCount = computed(
    () => rowList.value.filter((r) => r.state === 'cancelled').length
  )
  const settledCount = computed(
    () => doneCount.value + failedCount.value + cancelledCount.value
  )
  const successRows = computed(() => rowList.value.filter((r) => r.state === 'done'))

  /** 运行中已经过去的毫秒数（ticker 驱动，避免组件各自 setInterval） */
  const elapsedMs = computed(() => {
    if (!startedAt.value) return 0
    void tick.value
    const end = finishedAt.value ?? Date.now()
    return Math.max(0, end - startedAt.value)
  })

  /** 预计总组数：复式按注数算，单式按 count 算 */
  const plannedTickets = computed(() => {
    const p = params.value
    if (p.mode === 'single') return p.count * Math.max(1, selected.value.length)
    const frontCombos = combination(p.frontCount, 5)
    const backCombos = combination(p.backCount, 2)
    return frontCombos * backCombos * Math.max(1, selected.value.length)
  })

  const plannedCost = computed(() => plannedTickets.value * 2)

  function combination(n: number, k: number) {
    if (k > n || k < 0) return 0
    let result = 1
    for (let i = 1; i <= k; i += 1) {
      result = (result * (n - k + i)) / i
    }
    return Math.round(result)
  }

  async function loadAlgorithms(force = false) {
    if (algorithmsLoading.value) return algorithms.value
    if (!force && algorithms.value.length) return algorithms.value
    algorithmsLoading.value = true
    algorithmsError.value = null
    try {
      const list = await getAlgorithms()
      algorithms.value = list
      // 后端若没有 markov/ensemble，回退到真实存在的算法，不能假装它们能跑
      const ids = new Set(list.map((a) => a.id))
      const keep = selected.value.filter((id) => ids.has(id))
      if (!keep.length) {
        selected.value = list.slice(0, 3).map((a) => a.id)
      }
      return list
    } catch (error) {
      algorithmsError.value = describe(error).message
      return []
    } finally {
      algorithmsLoading.value = false
    }
  }

  function setSelection(methods: string[]) {
    selected.value = [...new Set(methods)]
  }

  function toggleMethod(method: string) {
    if (selected.value.includes(method)) {
      selected.value = selected.value.filter((m) => m !== method)
    } else {
      selected.value = [...selected.value, method]
    }
  }

  function setParams(patch: Partial<RunParams>) {
    params.value = { ...params.value, ...patch }
  }

  function toRequest(method: string): PredictionRequest {
    const p = params.value
    const base: PredictionRequest = {
      method,
      count: p.count,
      periods: p.periods,
      missing_mode: p.missingMode
    }
    if (p.mode === 'compound') {
      base.compound_mode = true
      base.front_count = p.frontCount
      base.back_count = p.backCount
    }
    return base
  }

  function ensureRow(method: string): MethodRun {
    const info = algorithms.value.find((a) => a.id === method)
    if (!rows.value[method]) {
      rows.value[method] = {
        method,
        name: info?.name || method,
        state: 'queued',
        elapsedMs: null,
        startedAt: null,
        finishedAt: null,
        error: null,
        prediction: null,
        predictions: [],
        compound: null
      }
    }
    return rows.value[method]
  }

  async function executeOne(method: string) {
    const row = ensureRow(method)
    const controller = new AbortController()
    controllers.set(method, controller)

    row.state = 'running'
    row.startedAt = Date.now()
    row.error = null

    try {
      const res = await executePrediction(toRequest(method), {
        signal: controller.signal,
        timeout: 180_000
      })
      row.predictions = res.predictions ?? []
      row.prediction = row.predictions[0] ?? null
      row.compound = res.compound ?? null
      row.state = row.prediction || row.compound ? 'done' : 'failed'
      if (row.state === 'failed') row.error = '后端返回了空结果'
    } catch (error) {
      if (isAbortError(error)) {
        row.state = 'cancelled'
        row.error = '已取消'
      } else {
        row.state = 'failed'
        row.error = describe(error).message
      }
    } finally {
      row.finishedAt = Date.now()
      row.elapsedMs = row.finishedAt - (row.startedAt ?? row.finishedAt)
      controllers.delete(method)
    }
  }

  async function persist() {
    const results: RunMethodResult[] = rowList.value.map((row) => ({
      method: row.method,
      name: row.name,
      ok: row.state === 'done',
      elapsed_ms: row.elapsedMs ?? 0,
      prediction: row.prediction,
      predictions: row.predictions,
      compound: row.compound,
      error: row.error
    }))

    if (!results.length) return
    saveState.value = 'saving'
    persistError.value = null
    try {
      run.value = await saveRun({
        mode: params.value.mode,
        params: {
          periods: params.value.periods,
          count: params.value.count,
          mode: params.value.mode,
          front_count: params.value.frontCount,
          back_count: params.value.backCount
        },
        results
      })
      saveState.value = 'saved'
      void loadRecent()
    } catch (error) {
      saveState.value = 'failed'
      persistError.value = describe(error).message
    }
  }

  async function runAll() {
    if (running.value || !selected.value.length) return
    if (ticker !== null) window.clearInterval(ticker)

    run.value = null
    persistError.value = null
    saveState.value = 'idle'
    rows.value = {}
    running.value = true
    startedAt.value = Date.now()
    finishedAt.value = null
    tick.value = 0

    for (const method of selected.value) ensureRow(method)

    ticker = window.setInterval(() => {
      tick.value += 1
    }, 250)

    const queue = [...selected.value]
    const workers = Array.from({ length: Math.min(CONCURRENCY, queue.length) }, async () => {
      while (queue.length) {
        const method = queue.shift()
        if (!method) break
        if (!running.value) {
          const row = ensureRow(method)
          row.state = 'cancelled'
          row.error = '已取消'
          continue
        }
        await executeOne(method)
      }
    })

    try {
      await Promise.all(workers)
    } finally {
      running.value = false
      finishedAt.value = Date.now()
      if (ticker !== null) {
        window.clearInterval(ticker)
        ticker = null
      }
      controllers = new Map()
      await persist()
    }
  }

  function cancelAll() {
    if (!running.value) return
    running.value = false
    controllers.forEach((controller) => controller.abort())
    controllers = new Map()
  }

  async function retry(method: string) {
    if (running.value) return
    ensureRow(method)
    const previous = rows.value[method]
    rows.value[method] = {
      method,
      name: previous?.name ?? method,
      state: 'queued',
      elapsedMs: null,
      startedAt: null,
      finishedAt: null,
      error: null,
      prediction: null,
      predictions: [],
      compound: null
    }
    running.value = true
    startedAt.value = Date.now()
    finishedAt.value = null
    ticker = window.setInterval(() => {
      tick.value += 1
    }, 250)
    try {
      await executeOne(method)
    } finally {
      running.value = false
      finishedAt.value = Date.now()
      if (ticker !== null) {
        window.clearInterval(ticker)
        ticker = null
      }
      await persist()
    }
  }

  function reset() {
    cancelAll()
    rows.value = {}
    run.value = null
    persistError.value = null
    saveState.value = 'idle'
    startedAt.value = null
    finishedAt.value = null
  }

  async function loadRecent(limit = 8) {
    try {
      const res = await getRuns(limit)
      recent.value = res.items ?? []
    } catch {
      /* 最近运行只是辅助信息，失败不打扰用户 */
    }
  }

  return {
    algorithms,
    algorithmsLoading,
    algorithmsError,
    selected,
    params,
    rows,
    running,
    startedAt,
    finishedAt,
    elapsedMs,
    run,
    persistError,
    saveState,
    recent,
    selectedAlgorithms,
    rowList,
    doneCount,
    failedCount,
    cancelledCount,
    settledCount,
    successRows,
    plannedTickets,
    plannedCost,
    loadAlgorithms,
    setSelection,
    toggleMethod,
    setParams,
    runAll,
    cancelAll,
    retry,
    reset,
    loadRecent,
    toRequest
  }
})