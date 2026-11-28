import { defineStore } from 'pinia'
import { ref, watch } from 'vue'

const LS_KEY = 'dlt.settings.v2'

/**
 * 设置只保留"真的会被用到"的项。
 * 每一项都在代码里有消费者；没有消费者的开关不放进这个界面。
 */
export interface AppSettings {
  /** 预测默认用多少期历史 */
  defaultPeriods: number
  /** 预测默认出几组 */
  defaultCount: number
  /** 预测默认选中的算法 */
  defaultMethods: string[]
  /** 是否每 15s 探测后端健康 */
  autoProbe: boolean
  /** 打开工作台时，若数据超过 1 天是否自动拉新 */
  autoUpdate: boolean
  /** 验证默认回测多少期 */
  verifyIssues: number
  /** 验证固定随机种子（空字符串 = 每次随机） */
  verifySeed: string
  /** 结果里是否展示模型自评置信度 */
  showConfidence: boolean
}

const DEFAULTS: AppSettings = {
  defaultPeriods: 500,
  defaultCount: 5,
  defaultMethods: ['markov', 'ensemble', 'frequency'],
  autoProbe: true,
  autoUpdate: false,
  verifyIssues: 60,
  verifySeed: '',
  showConfidence: true
}

function load(): AppSettings {
  try {
    const raw = localStorage.getItem(LS_KEY)
    if (!raw) return { ...DEFAULTS }
    const parsed = JSON.parse(raw) as Partial<AppSettings>
    return {
      defaultPeriods: clamp(Number(parsed.defaultPeriods) || DEFAULTS.defaultPeriods, 30, 2700),
      defaultCount: clamp(Number(parsed.defaultCount) || DEFAULTS.defaultCount, 1, 10),
      defaultMethods:
        Array.isArray(parsed.defaultMethods) && parsed.defaultMethods.length
          ? parsed.defaultMethods.filter((m) => typeof m === 'string')
          : [...DEFAULTS.defaultMethods],
      autoProbe: parsed.autoProbe !== false,
      autoUpdate: parsed.autoUpdate === true,
      verifyIssues: clamp(Number(parsed.verifyIssues) || DEFAULTS.verifyIssues, 20, 120),
      verifySeed: typeof parsed.verifySeed === 'string' ? parsed.verifySeed : '',
      showConfidence: parsed.showConfidence !== false
    }
  } catch {
    return { ...DEFAULTS }
  }
}

function clamp(n: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Math.round(n)))
}

export const useSettingsStore = defineStore('settings', () => {
  const state = ref<AppSettings>(load())

  function update(patch: Partial<AppSettings>) {
    state.value = { ...state.value, ...patch }
  }

  function reset() {
    state.value = { ...DEFAULTS }
  }

  watch(
    state,
    (value) => {
      try {
        localStorage.setItem(LS_KEY, JSON.stringify(value))
      } catch {
        /* 隐私模式下忽略 */
      }
    },
    { deep: true }
  )

  return {
    state,
    update,
    reset,
    DEFAULTS
  }
})