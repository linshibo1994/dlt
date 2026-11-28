<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useDialog, useMessage } from 'naive-ui'
import {
  AppButton,
  MetricBlock,
  SegmentedControl,
  SourceTag,
  SurfacePanel,
  ToggleSwitch
} from '@/components/ui'
import { useSettingsStore } from '@/stores/settings'
import { useUiStore } from '@/stores/ui'
import { useSystemStore } from '@/stores/system'
import { usePredictStore } from '@/stores/predict'
import { clearServerCache } from '@/api/system'
import { clearEvalSnapshot } from '@/lib/evalCache'
import { formatDuration, formatInt, relativeTime } from '@/lib/format'
import type { Density, ThemeMode } from '@/stores/ui'
import type { SegOption } from '@/components/ui/types'

const dialog = useDialog()
const message = useMessage()
const settings = useSettingsStore()
const ui = useUiStore()
const system = useSystemStore()
const predict = usePredictStore()

const themeOptions: SegOption[] = [
  { label: '纸面', value: 'light' },
  { label: '墨底', value: 'dark' },
  { label: '跟随系统', value: 'auto' }
]

const densityOptions: SegOption[] = [
  { label: '舒展', value: 'comfortable' },
  { label: '紧凑', value: 'compact' }
]

const clearing = ref(false)
const loadingInfo = ref(false)

const infoRows = computed(() => {
  const info = system.info
  if (!info) return []
  return [
    { label: '接口版本', value: info.api_version ?? '—' },
    { label: '算法数量', value: info.algorithm_count != null ? formatInt(info.algorithm_count) : '—' },
    { label: '历史期数', value: info.total_periods != null ? formatInt(info.total_periods) : '—' },
    {
      label: '数据区间',
      value: info.date_range ? `${info.date_range.start} → ${info.date_range.end}` : '—'
    },
    {
      label: '运行存证',
      value: info.run_records != null ? `${formatInt(info.run_records)} 份` : '—'
    },
    {
      label: '服务运行',
      value: info.uptime_seconds != null ? formatDuration(info.uptime_seconds * 1000) : '—'
    },
    { label: '缓存目录', value: info.cache_dir ?? '—' },
    { label: '模型目录', value: info.models_dir ?? '—' }
  ]
})

const components = computed(() => Object.entries(system.components ?? {}))

function setTheme(value: string) {
  const allowed: ThemeMode[] = ['light', 'dark', 'auto']
  if (allowed.includes(value as ThemeMode)) ui.setTheme(value as ThemeMode)
}

function setDensity(value: string) {
  const next: Density = value === 'compact' ? 'compact' : 'comfortable'
  ui.setDensity(next)
}

function setDefaultPeriods(value: number) {
  settings.update({ defaultPeriods: Math.min(2748, Math.max(100, Math.round(value) || 500)) })
}

function setDefaultCount(value: number) {
  settings.update({ defaultCount: Math.min(10, Math.max(1, Math.round(value) || 5)) })
}

function toggleDefaultMethod(method: string) {
  const current = settings.state.defaultMethods
  const next = current.includes(method)
    ? current.filter(item => item !== method)
    : [...current, method]
  settings.update({ defaultMethods: next })
  predict.setSelection(next)
}

async function probe() {
  await system.probe()
  message.info(system.online ? `已连接 · ${system.latencyMs}ms` : '未连接')
}

async function loadInfo() {
  loadingInfo.value = true
  await system.loadInfo()
  loadingInfo.value = false
  if (!system.info) message.warning('系统信息读取失败')
}

function clearCache() {
  dialog.warning({
    title: '清理服务端缓存',
    content: '只会删除缓存文件，不改动 data/ 下的原始开奖数据与日志。',
    positiveText: '清理',
    negativeText: '取消',
    onPositiveClick: async () => {
      clearing.value = true
      try {
        const result = await clearServerCache()
        message.success(`已清理 ${result.cleared} 项，释放约 ${result.freed_mb} MB`)
      } catch (error) {
        message.error((error as { message?: string }).message ?? '清理失败')
      } finally {
        clearing.value = false
      }
    }
  })
}

function resetSettings() {
  dialog.warning({
    title: '恢复默认设置',
    content: '界面偏好与预测默认值会回到初始状态，历史存证不受影响。',
    positiveText: '恢复',
    negativeText: '取消',
    onPositiveClick: () => {
      settings.reset()
      message.success('已恢复默认设置')
    }
  })
}

function dropSnapshot() {
  clearEvalSnapshot()
  message.success('已清除本地回测快照')
}

onMounted(async () => {
  await predict.loadAlgorithms()
  if (!system.info) void loadInfo()
})
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">设置</h2>
        <p class="page-sub">
          这里每个开关都真的接在某个行为上；调完立即生效，也会记住。
        </p>
      </div>
      <div class="page-actions">
        <AppButton size="sm" variant="quiet" @click="resetSettings">恢复默认</AppButton>
      </div>
    </header>

    <div class="grid">
      <SurfacePanel class="col-6" title="外观" meta="主题切换也支持顶栏按钮与 ⌘K">
        <div class="setting">
          <div class="setting__head">
            <span class="setting__label">主题</span>
            <span class="caption">当前：{{ ui.resolved === 'dark' ? '墨底' : '纸面' }}</span>
          </div>
          <SegmentedControl
            :options="themeOptions"
            :model-value="ui.themeMode"
            aria-label="主题"
            size="sm"
            @update:model-value="setTheme"
          />
        </div>

        <div class="setting">
          <div class="setting__head">
            <span class="setting__label">密度</span>
            <span class="caption">紧凑会缩小行高与间距</span>
          </div>
          <SegmentedControl
            :options="densityOptions"
            :model-value="ui.density"
            aria-label="界面密度"
            size="sm"
            @update:model-value="setDensity"
          />
        </div>

        <div class="setting setting--inline">
          <ToggleSwitch
            :model-value="ui.motion"
            label="界面动效"
            hint="关闭后只保留 1ms 状态变化"
            @update:model-value="ui.setMotion"
          />
        </div>
      </SurfacePanel>

      <SurfacePanel class="col-6" title="预测默认值" meta="新建一次预测时使用">
        <div class="setting setting--grid">
          <label class="field">
            <span class="field__label">默认期数</span>
            <input
              class="input input--sm num"
              type="number"
              min="100"
              max="2748"
              :value="settings.state.defaultPeriods"
              @change="
                setDefaultPeriods(Number(($event.target as HTMLInputElement).value))
              "
            />
            <span class="field__hint">100–2748</span>
          </label>

          <label class="field">
            <span class="field__label">默认注数</span>
            <input
              class="input input--sm num"
              type="number"
              min="1"
              max="10"
              :value="settings.state.defaultCount"
              @change="setDefaultCount(Number(($event.target as HTMLInputElement).value))"
            />
            <span class="field__hint">1–10</span>
          </label>
        </div>

        <div class="setting">
          <div class="setting__head">
            <span class="setting__label">默认算法</span>
            <span class="caption">{{ settings.state.defaultMethods.length }} 个已选</span>
          </div>
          <div class="chips">
            <button
              v-for="item in predict.algorithms"
              :key="item.id"
              type="button"
              class="chip"
              :class="{ 'chip--on': settings.state.defaultMethods.includes(item.id) }"
              @click="toggleDefaultMethod(item.id)"
            >
              {{ item.name }}
            </button>
          </div>
        </div>

        <div class="setting setting--inline">
          <ToggleSwitch
            :model-value="settings.state.showConfidence"
            label="显示模型自评置信度"
            hint="展示的是后端 0–1 原值，不是中奖概率"
            @update:model-value="value => settings.update({ showConfidence: value })"
          />
        </div>
      </SurfacePanel>
    </div>

    <div class="grid">
      <SurfacePanel class="col-6" title="数据与验证" meta="影响启动时的行为">
        <div class="setting setting--inline">
          <ToggleSwitch
            :model-value="settings.state.autoProbe"
            label="自动探测后端状态"
            hint="每 15 秒一次真实健康检查"
            @update:model-value="value => settings.update({ autoProbe: value })"
          />
        </div>

        <div class="setting setting--inline">
          <ToggleSwitch
            :model-value="settings.state.autoUpdate"
            label="打开工作台时检查数据更新"
            hint="数据不是今天的时候会尝试抓取一次"
            @update:model-value="value => settings.update({ autoUpdate: value })"
          />
        </div>

        <div class="setting setting--grid">
          <label class="field">
            <span class="field__label">回测窗口</span>
            <input
              class="input input--sm num"
              type="number"
              min="20"
              max="120"
              :value="settings.state.verifyIssues"
              @change="
                settings.update({
                  verifyIssues: Math.min(
                    120,
                    Math.max(20, Number(($event.target as HTMLInputElement).value) || 60)
                  )
                })
              "
            />
            <span class="field__hint">20–120 期</span>
          </label>

          <label class="field">
            <span class="field__label">默认种子</span>
            <input
              class="input input--sm num"
              type="text"
              inputmode="numeric"
              :value="settings.state.verifySeed"
              placeholder="留空 = 随机"
              @change="settings.update({ verifySeed: ($event.target as HTMLInputElement).value })"
            />
            <span class="field__hint">固定后回测可复现</span>
          </label>
        </div>

        <template #footer>
          <AppButton size="sm" variant="quiet" @click="dropSnapshot">清除本地回测快照</AppButton>
        </template>
      </SurfacePanel>

      <SurfacePanel class="col-6" title="服务" meta="状态全部来自真实请求">
        <template #actions>
          <SourceTag :kind="system.online === false ? 'missing' : 'live'" />
        </template>

        <div class="service">
          <MetricBlock
            label="连接"
            :value="system.statusText"
            :hint="system.checkedAt ? `检查于 ${relativeTime(system.checkedAt)}` : '尚未检查'"
            size="md"
            :tone="system.online === false ? 'muted' : 'default'"
          />
          <MetricBlock
            label="往返"
            :value="system.latencyMs != null ? String(system.latencyMs) : '—'"
            unit="ms"
            size="md"
          />
        </div>

        <p v-if="system.error" class="error-box">{{ system.error }}</p>

        <div v-if="components.length" class="components">
          <span class="label">组件</span>
          <ul class="components__list">
            <li v-for="[name, ok] in components" :key="name">
              <span class="dot" :data-ok="ok" />
              <span>{{ name }}</span>
              <span class="caption">{{ ok ? '正常' : '异常' }}</span>
            </li>
          </ul>
        </div>

        <div class="rule rule--dash" />

        <dl class="info">
          <template v-for="row in infoRows" :key="row.label">
            <dt class="caption">{{ row.label }}</dt>
            <dd class="num">{{ row.value }}</dd>
          </template>
        </dl>

        <template #footer>
          <AppButton size="sm" :loading="system.checking" @click="probe">重新探测</AppButton>
          <AppButton size="sm" variant="quiet" :loading="loadingInfo" @click="loadInfo">
            读取系统信息
          </AppButton>
          <AppButton size="sm" variant="quiet" :loading="clearing" @click="clearCache">
            清理服务端缓存
          </AppButton>
        </template>
      </SurfacePanel>
    </div>
  </div>
</template>

<style scoped>
.setting {
  padding: var(--s-3) 0;
  border-bottom: 1px solid var(--rule-hair);
}

.setting:last-child {
  border-bottom: 0;
  padding-bottom: 0;
}

.setting--inline {
  padding: var(--s-3) 0;
}

.setting__head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: var(--s-3);
  margin-bottom: var(--s-2);
}

.setting__label {
  font-size: var(--fs-13);
  font-weight: 500;
}

.setting--grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--s-4);
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: var(--s-2);
}

.service {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--s-4);
}

.components {
  margin-top: var(--s-3);
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.components__list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.components__list li {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  font-size: var(--fs-12);
}

.info {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.4fr);
  gap: 4px var(--s-4);
  margin: var(--s-3) 0 0;
}

.info dt {
  color: var(--text-3);
}

.info dd {
  margin: 0;
  font-size: var(--fs-12);
  overflow-wrap: anywhere;
}

@media (max-width: 760px) {
  .setting--grid,
  .service {
    grid-template-columns: 1fr;
  }
}
</style>