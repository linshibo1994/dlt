<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { useMessage } from 'naive-ui'
import { useUiStore } from '@/stores/ui'
import { useSystemStore } from '@/stores/system'
import { allNav } from '@/config/nav'
import { updateLotteryData } from '@/api/data'

interface Command {
  id: string
  label: string
  hint: string
  group: string
  kbd?: string
  keywords?: string
  run: () => unknown
}

const ui = useUiStore()
const system = useSystemStore()
const router = useRouter()
const message = useMessage()

const query = ref('')
const cursor = ref(0)
const busy = ref(false)
const inputEl = ref<HTMLInputElement | null>(null)
const listEl = ref<HTMLElement | null>(null)

const commands = computed<Command[]>(() => [
  ...allNav.map((item) => ({
    id: `go:${item.to}`,
    label: item.label,
    hint: item.hint,
    group: '前往',
    kbd: item.kbd,
    keywords: item.to,
    run: () => {
      void router.push(item.to)
    }
  })),
  {
    id: 'act:forecast',
    label: '开始一次预测',
    hint: '用默认三个算法立刻出号',
    group: '动作',
    kbd: 'P',
    keywords: 'predict 预测 跑',
    run: () => router.push({ path: '/predict', query: { autorun: '1' } })
  },
  {
    id: 'act:update',
    label: '更新开奖数据',
    hint: '从数据源拉取最新一期并写入缓存',
    group: '动作',
    keywords: 'update data 更新 开奖',
    run: async () => {
      const res = await updateLotteryData()
      if (res.skipped) {
        message.info(res.message || '数据已是最新，无需更新')
      } else {
        message.success(
          `已更新 ${res.updated_count} 期，最新 ${res.latest_issue ?? '—'}`
        )
      }
      await system.refresh()
    }
  },
  {
    id: 'act:probe',
    label: '重新探测后端',
    hint: '检查 API 服务与本地面板是否连通',
    group: '动作',
    keywords: 'health probe 健康 探测',
    run: async () => {
      await system.refresh()
      if (system.online) message.success(`已连接 · ${system.latencyMs ?? '?'}ms`)
      else message.error(system.error || '仍无法连接后端')
    }
  },
  {
    id: 'act:theme',
    label: `切换主题（当前：${
      ui.themeMode === 'dark' ? '深色' : ui.themeMode === 'auto' ? '跟随系统' : '浅色'
    }）`,
    hint: '浅色 → 深色 → 跟随系统',
    group: '偏好',
    keywords: 'theme dark light 主题 深色 浅色',
    run: () => ui.cycleTheme()
  },
  {
    id: 'act:density',
    label: `切换密度（当前：${ui.density === 'compact' ? '紧凑' : '标准'}）`,
    hint: '紧凑会压缩行高，一屏看到更多',
    group: '偏好',
    keywords: 'density compact 密度 紧凑',
    run: () => ui.setDensity(ui.density === 'compact' ? 'comfortable' : 'compact')
  },
  {
    id: 'act:motion',
    label: `切换动效（当前：${ui.motion ? '开启' : '关闭'}）`,
    hint: '关闭后所有过渡降为瞬时',
    group: '偏好',
    keywords: 'motion animation 动效 动画',
    run: () => ui.setMotion(!ui.motion)
  }
])

const filtered = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return commands.value
  return commands.value.filter((c) =>
    `${c.label} ${c.hint} ${c.keywords ?? ''}`.toLowerCase().includes(q)
  )
})

const grouped = computed(() => {
  const map = new Map<string, Command[]>()
  for (const cmd of filtered.value) {
    const arr = map.get(cmd.group) || []
    arr.push(cmd)
    map.set(cmd.group, arr)
  }
  return [...map.entries()]
})

const flat = computed(() => grouped.value.flatMap(([, items]) => items))

watch(query, () => {
  cursor.value = 0
})

watch(
  () => ui.paletteOpen,
  async (open) => {
    if (open) {
      query.value = ''
      cursor.value = 0
      await nextTick()
      inputEl.value?.focus()
    }
  }
)

function move(delta: number) {
  const total = flat.value.length
  if (!total) return
  cursor.value = (cursor.value + delta + total) % total
  nextTick(() => {
    const node = listEl.value?.querySelector<HTMLElement>('[data-active="true"]')
    node?.scrollIntoView({ block: 'nearest' })
  })
}

async function run(cmd: Command | undefined) {
  if (!cmd || busy.value) return
  busy.value = true
  try {
    await cmd.run()
    ui.paletteOpen = false
  } catch (error) {
    message.error(error instanceof Error ? error.message : String(error))
  } finally {
    busy.value = false
  }
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'ArrowDown') {
    event.preventDefault()
    move(1)
  } else if (event.key === 'ArrowUp') {
    event.preventDefault()
    move(-1)
  } else if (event.key === 'Enter') {
    event.preventDefault()
    run(flat.value[cursor.value])
  } else if (event.key === 'Escape') {
    event.preventDefault()
    ui.paletteOpen = false
  }
}

function indexOf(cmd: Command) {
  return flat.value.findIndex((item) => item.id === cmd.id)
}

onBeforeUnmount(() => {
  document.body.classList.remove('is-locked')
})

watch(
  () => ui.paletteOpen,
  (open) => {
    document.body.classList.toggle('is-locked', open)
  }
)
</script>

<template>
  <Teleport to="body">
    <div v-if="ui.paletteOpen" class="palette" role="dialog" aria-modal="true" aria-label="命令面板">
      <button type="button" class="palette__mask" aria-label="关闭" @click="ui.paletteOpen = false" />
      <div class="palette__panel">
        <div class="palette__input">
          <span class="palette__prompt num" aria-hidden="true">›</span>
          <input
            ref="inputEl"
            v-model="query"
            type="text"
            class="palette__field"
            placeholder="搜索页面、动作，或输入关键词"
            role="combobox"
            aria-expanded="true"
            aria-controls="palette-list"
            aria-autocomplete="list"
            @keydown="onKeydown"
          />
          <kbd class="kbd">esc</kbd>
        </div>

        <div id="palette-list" ref="listEl" class="palette__list" role="listbox">
          <template v-for="[group, items] in grouped" :key="group">
            <div class="palette__group label">{{ group }}</div>
            <button
              v-for="cmd in items"
              :key="cmd.id"
              type="button"
              class="palette__item"
              role="option"
              :aria-selected="indexOf(cmd) === cursor"
              :data-active="indexOf(cmd) === cursor"
              @mouseenter="cursor = indexOf(cmd)"
              @click="run(cmd)"
            >
              <span class="palette__label">{{ cmd.label }}</span>
              <span class="palette__hint">{{ cmd.hint }}</span>
              <kbd v-if="cmd.kbd" class="kbd">{{ cmd.kbd }}</kbd>
            </button>
          </template>

          <div v-if="!filtered.length" class="palette__empty">
            没有匹配「{{ query }}」的命令。
          </div>
        </div>

        <div class="palette__foot">
          <span><kbd class="kbd">↑</kbd><kbd class="kbd">↓</kbd> 选择</span>
          <span><kbd class="kbd">enter</kbd> 执行</span>
          <span v-if="busy" class="palette__busy">执行中…</span>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.palette {
  position: fixed;
  inset: 0;
  z-index: var(--z-palette);
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: 12vh 16px 16px;
}
.palette__mask {
  position: absolute;
  inset: 0;
  border: 0;
  background: rgba(25, 26, 22, 0.34);
  cursor: pointer;
}
.palette__panel {
  position: relative;
  width: min(560px, 100%);
  background: var(--paper);
  border: 1px solid var(--rule-strong);
  border-radius: var(--r-2);
  box-shadow: var(--shadow-2);
  animation: pop-in var(--dur-2) var(--ease-out) both;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.palette__input {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--rule);
}
.palette__prompt {
  color: var(--stamp);
  font-size: 15px;
}
.palette__field {
  flex: 1;
  min-width: 0;
  border: 0;
  outline: 0;
  background: transparent;
  color: var(--text-1);
  font-size: var(--fs-14);
  font-family: var(--font-sans);
}
.palette__field::placeholder {
  color: var(--text-4);
}
.palette__list {
  max-height: 52vh;
  overflow-y: auto;
  padding: 6px;
}
.palette__group {
  padding: 8px 8px 4px;
}
.palette__item {
  display: grid;
  grid-template-columns: 1fr auto;
  grid-template-areas: 'label kbd' 'hint hint';
  gap: 2px 10px;
  width: 100%;
  text-align: left;
  padding: 8px;
  border: 1px solid transparent;
  border-radius: var(--r-1);
  background: none;
  cursor: pointer;
  color: var(--text-1);
}
.palette__item[data-active='true'] {
  background: var(--paper-2);
  border-color: var(--rule);
}
.palette__label {
  grid-area: label;
  font-size: var(--fs-13);
  font-weight: 500;
}
.palette__hint {
  grid-area: hint;
  font-size: var(--fs-11);
  color: var(--text-3);
  line-height: 1.5;
}
.palette__item .kbd {
  grid-area: kbd;
  align-self: center;
}
.palette__empty {
  padding: 24px 12px;
  text-align: center;
  color: var(--text-3);
  font-size: var(--fs-12);
}
.palette__foot {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 8px 14px;
  border-top: 1px solid var(--rule);
  background: var(--stub);
  font-size: var(--fs-11);
  color: var(--text-3);
}
.palette__foot .kbd + .kbd {
  margin-left: 2px;
}
.palette__busy {
  margin-left: auto;
  color: var(--ink-blue);
}
</style>