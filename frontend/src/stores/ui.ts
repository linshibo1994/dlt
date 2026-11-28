import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'

export type ThemeMode = 'light' | 'dark' | 'auto'
export type Density = 'comfortable' | 'compact'

const LS_KEY = 'dlt.ui.v2'

interface PersistedUi {
  themeMode: ThemeMode
  density: Density
  motion: boolean
  sidebarCollapsed: boolean
}

function load(): PersistedUi {
  const fallback: PersistedUi = {
    themeMode: 'light',
    density: 'comfortable',
    motion: true,
    sidebarCollapsed: false
  }
  try {
    const raw = localStorage.getItem(LS_KEY)
    if (!raw) return fallback
    const parsed = JSON.parse(raw) as Partial<PersistedUi>
    return {
      themeMode:
        parsed.themeMode === 'dark' || parsed.themeMode === 'auto'
          ? parsed.themeMode
          : 'light',
      density: parsed.density === 'compact' ? 'compact' : 'comfortable',
      motion: parsed.motion !== false,
      sidebarCollapsed: parsed.sidebarCollapsed === true
    }
  } catch {
    return fallback
  }
}

export const useUiStore = defineStore('ui', () => {
  const saved = load()

  const themeMode = ref<ThemeMode>(saved.themeMode)
  const density = ref<Density>(saved.density)
  const motion = ref(saved.motion)
  const sidebarCollapsed = ref(saved.sidebarCollapsed)
  /** ⌘K 命令面板：纯会话状态，不持久化 */
  const paletteOpen = ref(false)

  const systemDark = ref(
    typeof window !== 'undefined' &&
      window.matchMedia('(prefers-color-scheme: dark)').matches
  )

  /** 实际生效的主题：auto 时跟随系统 */
  const resolved = computed<'light' | 'dark'>(() =>
    themeMode.value === 'auto'
      ? systemDark.value
        ? 'dark'
        : 'light'
      : themeMode.value
  )

  const isDark = computed(() => resolved.value === 'dark')

  function applyToDom() {
    const root = document.documentElement
    root.dataset.theme = resolved.value
    root.dataset.motion = motion.value ? 'on' : 'off'
    root.dataset.density = density.value
  }

  function persist() {
    try {
      localStorage.setItem(
        LS_KEY,
        JSON.stringify({
          themeMode: themeMode.value,
          density: density.value,
          motion: motion.value,
          sidebarCollapsed: sidebarCollapsed.value
        } satisfies PersistedUi)
      )
    } catch {
      /* 隐私模式写不进去，不影响使用 */
    }
  }

  function setTheme(mode: ThemeMode) {
    themeMode.value = mode
  }

  function cycleTheme() {
    themeMode.value =
      themeMode.value === 'light'
        ? 'dark'
        : themeMode.value === 'dark'
          ? 'auto'
          : 'light'
  }

  function toggleSidebar() {
    sidebarCollapsed.value = !sidebarCollapsed.value
  }

  function setDensity(next: Density) {
    density.value = next
  }

  function setMotion(enabled: boolean) {
    motion.value = enabled
  }

  let mql: MediaQueryList | null = null
  function initSystemListener() {
    if (typeof window === 'undefined') return
    mql = window.matchMedia('(prefers-color-scheme: dark)')
    const onChange = (e: MediaQueryListEvent) => {
      systemDark.value = e.matches
    }
    mql.addEventListener('change', onChange)
    systemDark.value = mql.matches
  }

  watch([themeMode, density, motion, sidebarCollapsed], () => {
    applyToDom()
    persist()
  })
  watch(resolved, applyToDom)

  applyToDom()

  return {
    themeMode,
    resolved,
    isDark,
    density,
    motion,
    sidebarCollapsed,
    paletteOpen,
    initSystemListener,
    setTheme,
    cycleTheme,
    toggleSidebar,
    setDensity,
    setMotion
  }
})