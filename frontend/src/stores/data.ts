import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { describe } from '@/api'
import {
  getDataStats,
  getHistoryData,
  getLatestData,
  updateLotteryData
} from '@/api/data'
import type {
  DataHistoryPage,
  DataStats,
  DataUpdateResult,
  LotteryResult
} from '@/types'

/**
 * 开奖数据：唯一来源就是后端 /api/data/*。
 * 这里不做任何本地计算，也不缓存假值——拿不到就是 null，由页面显示"—"。
 */
export const useDataStore = defineStore('data', () => {
  const latest = ref<LotteryResult | null>(null)
  const stats = ref<DataStats | null>(null)
  const history = ref<DataHistoryPage | null>(null)

  const historyQuery = ref({ page: 1, pageSize: 20, q: '' })

  const loadingLatest = ref(false)
  const loadingStats = ref(false)
  const loadingHistory = ref(false)
  const updating = ref(false)

  const latestError = ref<string | null>(null)
  const statsError = ref<string | null>(null)
  const historyError = ref<string | null>(null)
  const updateError = ref<string | null>(null)

  const loadedAt = ref<number | null>(null)

  const totalPeriods = computed(() => stats.value?.total_periods ?? null)
  const dateRange = computed(() => stats.value?.date_range ?? null)

  /** 顶部展示用："25128 期 · 2026-11-08" */
  const latestLabel = computed(() =>
    latest.value ? `${latest.value.issue} 期 · ${latest.value.date}` : null
  )

  const isFresh = computed(() => {
    if (!loadedAt.value) return false
    return Date.now() - loadedAt.value < 5 * 60 * 1000
  })

  async function loadLatest(force = false) {
    if (loadingLatest.value) return latest.value
    if (!force && latest.value && isFresh.value) return latest.value
    loadingLatest.value = true
    latestError.value = null
    try {
      latest.value = await getLatestData()
      loadedAt.value = Date.now()
      return latest.value
    } catch (error) {
      latestError.value = describe(error).message
      return null
    } finally {
      loadingLatest.value = false
    }
  }

  async function loadStats(force = false) {
    if (loadingStats.value) return stats.value
    if (!force && stats.value) return stats.value
    loadingStats.value = true
    statsError.value = null
    try {
      stats.value = await getDataStats()
      return stats.value
    } catch (error) {
      statsError.value = describe(error).message
      return null
    } finally {
      loadingStats.value = false
    }
  }

  async function loadHistory(patch: Partial<typeof historyQuery.value> = {}) {
    historyQuery.value = { ...historyQuery.value, ...patch }
    loadingHistory.value = true
    historyError.value = null
    try {
      history.value = await getHistoryData({
        page: historyQuery.value.page,
        pageSize: historyQuery.value.pageSize,
        q: historyQuery.value.q || undefined
      })
      return history.value
    } catch (error) {
      historyError.value = describe(error).message
      return null
    } finally {
      loadingHistory.value = false
    }
  }

  async function refreshAll() {
    await Promise.allSettled([loadLatest(true), loadStats(true)])
  }

  async function update(): Promise<DataUpdateResult | null> {
    if (updating.value) return null
    updating.value = true
    updateError.value = null
    try {
      const result = await updateLotteryData()
      await refreshAll()
      return result
    } catch (error) {
      updateError.value = describe(error).message
      return null
    } finally {
      updating.value = false
    }
  }

  return {
    latest,
    stats,
    history,
    historyQuery,
    loadingLatest,
    loadingStats,
    loadingHistory,
    updating,
    latestError,
    statsError,
    historyError,
    updateError,
    loadedAt,
    totalPeriods,
    dateRange,
    latestLabel,
    loadLatest,
    loadStats,
    loadHistory,
    refreshAll,
    update
  }
})