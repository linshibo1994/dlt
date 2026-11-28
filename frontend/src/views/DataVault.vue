<script setup lang="ts">
import { computed, h, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import type { DataTableColumns } from 'naive-ui'
import {
  AppButton,
  ChartFrame,
  DataSheet,
  SegmentedControl,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall
} from '@/components/ui'
import {
  getFrequencyAnalysis,
  getHotColdAnalysis,
  getMissingAnalysis,
  getTrendAnalysis
} from '@/api/analysis'
import type {
  FrequencyResult,
  HotColdResult,
  MissingResult,
  TrendResult
} from '@/api/analysis'
import { useDataStore } from '@/stores/data'
import { formatDate, formatInt } from '@/lib/format'
import { axisLabelStyle, splitLineStyle, tooltipStyle, useChartTheme } from '@/lib/chart'
import type { EChartsCoreOption } from '@/lib/echarts'
import type { LotteryResult } from '@/types'
import type { SegOption } from '@/components/ui/types'

const route = useRoute()
const router = useRouter()
const data = useDataStore()
const theme = useChartTheme()

type TabKey = 'records' | 'frequency' | 'hot-cold' | 'missing' | 'trend'

const tabs: SegOption[] = [
  { label: '记录', value: 'records' },
  { label: '频率', value: 'frequency' },
  { label: '冷热', value: 'hot-cold' },
  { label: '遗漏', value: 'missing' },
  { label: '走势', value: 'trend' }
]

const VALID: TabKey[] = ['records', 'frequency', 'hot-cold', 'missing', 'trend']

function normalizeTab(value: unknown): TabKey {
  if (value === 'topic') return 'frequency'
  if (typeof value === 'string' && (VALID as string[]).includes(value)) {
    return value as TabKey
  }
  return 'records'
}

const tab = ref<TabKey>(normalizeTab(route.query.tab))

function setTab(value: string) {
  tab.value = normalizeTab(value)
}

/* ------------------------------- 记录 ------------------------------- */

const search = ref(data.historyQuery.q)
let searchTimer: number | null = null

function onSearchInput(value: string) {
  search.value = value
  if (searchTimer) window.clearTimeout(searchTimer)
  searchTimer = window.setTimeout(() => {
    data.loadHistory({ q: value, page: 1 })
  }, 350)
}

const totalPages = computed(() => {
  const page = data.history
  if (!page) return 1
  return Math.max(1, Math.ceil(page.total / page.page_size))
})

const rowKey = (row: LotteryResult) => row.issue

const columns = computed<DataTableColumns<LotteryResult>>(() => [
  {
    title: '期号',
    key: 'issue',
    width: 110,
    render: row => h('span', { class: 'num strong' }, row.issue)
  },
  {
    title: '开奖日期',
    key: 'date',
    width: 120,
    render: row => h('span', { class: 'num caption' }, formatDate(row.date))
  },
  {
    title: '前区',
    key: 'front',
    render: row =>
      h(
        'div',
        { class: 'balls' },
        row.front_balls.map(n => h(TicketBall, { n, area: 'front', size: 'sm' }))
      )
  },
  {
    title: '后区',
    key: 'back',
    width: 120,
    render: row =>
      h(
        'div',
        { class: 'balls' },
        row.back_balls.map(n => h(TicketBall, { n, area: 'back', size: 'sm' }))
      )
  },
  {
    title: '销售额',
    key: 'sales',
    width: 130,
    align: 'right',
    render: row =>
      h('span', { class: 'num caption' }, row.sales ? formatInt(row.sales) : '—')
  }
])

async function loadRecords() {
  if (data.history) return
  await data.loadHistory({ page: 1, pageSize: 50, q: search.value })
}

function goPage(page: number) {
  const next = Math.min(totalPages.value, Math.max(1, page))
  void data.loadHistory({ page: next })
}

/* ------------------------------ 分析类 ------------------------------ */

const periods = ref(300)
const analysisForm = reactive({ periods: 300 })

const frequency = ref<FrequencyResult | null>(null)
const hotCold = ref<HotColdResult | null>(null)
const missing = ref<MissingResult | null>(null)
const trend = ref<TrendResult | null>(null)

const frequencyLoading = ref(false)
const hotColdLoading = ref(false)
const missingLoading = ref(false)
const trendLoading = ref(false)

const frequencyError = ref<string | null>(null)
const hotColdError = ref<string | null>(null)
const missingError = ref<string | null>(null)
const trendError = ref<string | null>(null)

const loaded = reactive<Record<string, boolean>>({})

async function loadFrequency(force = false) {
  if (frequencyLoading.value) return
  if (!force && loaded.frequency) return
  frequencyLoading.value = true
  frequencyError.value = null
  try {
    frequency.value = await getFrequencyAnalysis({ periods: analysisForm.periods })
    loaded.frequency = true
  } catch (error) {
    frequencyError.value = (error as { message?: string }).message ?? '读取失败'
  } finally {
    frequencyLoading.value = false
  }
}

async function loadHotCold(force = false) {
  if (hotColdLoading.value) return
  if (!force && loaded['hot-cold']) return
  hotColdLoading.value = true
  hotColdError.value = null
  try {
    hotCold.value = await getHotColdAnalysis({ periods: analysisForm.periods })
    loaded['hot-cold'] = true
  } catch (error) {
    hotColdError.value = (error as { message?: string }).message ?? '读取失败'
  } finally {
    hotColdLoading.value = false
  }
}

async function loadMissing(force = false) {
  if (missingLoading.value) return
  if (!force && loaded.missing) return
  missingLoading.value = true
  missingError.value = null
  try {
    missing.value = await getMissingAnalysis({ periods: analysisForm.periods })
    loaded.missing = true
  } catch (error) {
    missingError.value = (error as { message?: string }).message ?? '读取失败'
  } finally {
    missingLoading.value = false
  }
}

async function loadTrend(force = false) {
  if (trendLoading.value) return
  if (!force && loaded.trend) return
  trendLoading.value = true
  trendError.value = null
  try {
    trend.value = await getTrendAnalysis({ periods: analysisForm.periods })
    loaded.trend = true
  } catch (error) {
    trendError.value = (error as { message?: string }).message ?? '读取失败'
  } finally {
    trendLoading.value = false
  }
}

function ensureLoaded() {
  if (tab.value === 'records') void loadRecords()
  if (tab.value === 'frequency') void loadFrequency()
  if (tab.value === 'hot-cold') void loadHotCold()
  if (tab.value === 'missing') void loadMissing()
  if (tab.value === 'trend') void loadTrend()
}

async function applyPeriods() {
  analysisForm.periods = Math.min(2748, Math.max(50, Math.round(analysisForm.periods)))
  periods.value = analysisForm.periods
  loaded.frequency = false
  loaded['hot-cold'] = false
  loaded.missing = false
  loaded.trend = false
  ensureLoaded()
}

/* ------------------------------- 图表 ------------------------------- */

const frequencyChart = computed<EChartsCoreOption | null>(() => {
  const source = frequency.value
  if (!source?.front_frequency) return null
  const keys = Object.keys(source.front_frequency).sort((a, b) => Number(a) - Number(b))
  return {
    grid: { left: 44, right: 20, top: 24, bottom: 28 },
    xAxis: {
      type: 'category',
      data: keys,
      axisLabel: { ...axisLabelStyle(theme.value), interval: 0, fontSize: 10 },
      axisLine: { lineStyle: { color: theme.value.axis } }
    },
    yAxis: {
      type: 'value',
      axisLabel: axisLabelStyle(theme.value),
      splitLine: splitLineStyle(theme.value)
    },
    tooltip: { ...tooltipStyle(theme.value), trigger: 'axis' },
    series: [
      {
        type: 'bar',
        name: '出现次数',
        data: keys.map(key => source.front_frequency[key]),
        barWidth: '58%',
        itemStyle: { color: theme.value.c1 }
      }
    ]
  }
})

const backFrequencyChart = computed<EChartsCoreOption | null>(() => {
  const source = frequency.value
  if (!source?.back_frequency) return null
  const keys = Object.keys(source.back_frequency).sort((a, b) => Number(a) - Number(b))
  return {
    grid: { left: 40, right: 16, top: 24, bottom: 28 },
    xAxis: {
      type: 'category',
      data: keys,
      axisLabel: { ...axisLabelStyle(theme.value), interval: 0, fontSize: 10 },
      axisLine: { lineStyle: { color: theme.value.axis } }
    },
    yAxis: {
      type: 'value',
      axisLabel: axisLabelStyle(theme.value),
      splitLine: splitLineStyle(theme.value)
    },
    tooltip: { ...tooltipStyle(theme.value), trigger: 'axis' },
    series: [
      {
        type: 'bar',
        name: '出现次数',
        data: keys.map(key => source.back_frequency[key]),
        barWidth: '58%',
        itemStyle: { color: theme.value.c2 }
      }
    ]
  }
})

const missingRows = computed(() => {
  const source = missing.value
  if (!source) return { front: [], back: [] }
  const toRows = (record?: Record<string, number>) =>
    Object.entries(record ?? {})
      .map(([key, value]) => ({ n: Number(key), value }))
      .sort((a, b) => b.value - a.value)
  return { front: toRows(source.front_missing), back: toRows(source.back_missing) }
})

const trendChart = computed<EChartsCoreOption | null>(() => {
  const source = trend.value
  if (!source?.front_trend?.length) return null
  const points: Array<[number, number]> = []
  source.front_trend.forEach((item, index) => {
    item.front.forEach(n => points.push([index, n]))
  })
  return {
    grid: { left: 44, right: 20, top: 24, bottom: 52 },
    xAxis: {
      type: 'category',
      data: source.front_trend.map(item => item.issue),
      axisLabel: { ...axisLabelStyle(theme.value), fontSize: 10 },
      axisLine: { lineStyle: { color: theme.value.axis } }
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 36,
      axisLabel: axisLabelStyle(theme.value),
      splitLine: splitLineStyle(theme.value)
    },
    dataZoom: [
      { type: 'inside', start: 60, end: 100 },
      { type: 'slider', height: 14, bottom: 8, start: 60, end: 100 }
    ],
    tooltip: {
      ...tooltipStyle(theme.value),
      formatter: (params: unknown) => {
        const list = params as Array<{ value: [number, number] }>
        const point = list[0]
        if (!point) return ''
        const issue = source.front_trend[point.value[0]]?.issue ?? ''
        return `${issue} 期<br/>前区号码 ${point.value[1]}`
      }
    },
    series: [
      {
        type: 'scatter',
        symbolSize: 7,
        data: points,
        itemStyle: { color: theme.value.c1 }
      }
    ]
  }
})

/* ------------------------------ 交互 ------------------------------ */

watch(tab, value => {
  router.replace({ query: { ...route.query, tab: value } })
  ensureLoaded()
})

watch(
  () => route.query.tab,
  value => {
    const next = normalizeTab(value)
    if (next !== tab.value) tab.value = next
  }
)

onMounted(async () => {
  await data.loadLatest()
  ensureLoaded()
})
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">数据</h2>
        <p class="page-sub">
          开奖记录、频率、冷热、遗漏、走势，全部来自同一条数据链路，没有本地编造的数字。
        </p>
      </div>
      <div class="page-actions">
        <SegmentedControl
          :options="tabs"
          :model-value="tab"
          aria-label="数据视图"
          @update:model-value="setTab"
        />
      </div>
    </header>

    <!-- 记录 -->
    <template v-if="tab === 'records'">
      <SurfacePanel
        title="开奖记录"
        :meta="data.history ? `共 ${formatInt(data.history.total)} 期` : '尚未读取'"
      >
        <template #actions>
          <SourceTag kind="live" />
        </template>

        <div class="toolbar toolbar--search">
          <input
            class="input input--sm"
            type="search"
            placeholder="按期号或日期搜索，如 25128 / 2026-11"
            :value="search"
            aria-label="搜索开奖记录"
            @input="onSearchInput(($event.target as HTMLInputElement).value)"
          />
          <span class="toolbar__spacer" />
          <span v-if="data.history?.query" class="caption">
            搜索：<span class="mono">{{ data.history.query }}</span>
          </span>
        </div>

        <StateBlock
          v-if="data.historyError"
          kind="error"
          title="读取失败"
          :detail="data.historyError"
          compact
        >
          <AppButton size="sm" @click="data.loadHistory({})">重试</AppButton>
        </StateBlock>

        <DataSheet
          v-else
          :columns="columns"
          :data="data.history?.records ?? []"
          :loading="data.loadingHistory"
          :row-key="rowKey"
          :paginate="false"
          empty-text="没有匹配的记录"
          size="small"
        />

        <div class="pager">
          <AppButton
            size="sm"
            variant="quiet"
            :disabled="data.historyQuery.page <= 1"
            @click="goPage(data.historyQuery.page - 1)"
          >
            上一页
          </AppButton>
          <span class="caption num">
            {{ data.historyQuery.page }} / {{ totalPages }}
          </span>
          <AppButton
            size="sm"
            variant="quiet"
            :disabled="data.historyQuery.page >= totalPages"
            @click="goPage(data.historyQuery.page + 1)"
          >
            下一页
          </AppButton>
        </div>
      </SurfacePanel>
    </template>

    <!-- 频率 -->
    <template v-else-if="tab === 'frequency'">
      <div class="toolbar">
        <label class="field field--inline">
          <span class="field__label">统计窗口</span>
          <input v-model.number="analysisForm.periods" class="input input--sm num" type="number" min="50" max="2748" />
          <span class="field__hint">期</span>
        </label>
        <AppButton size="sm" :loading="frequencyLoading" @click="applyPeriods">重新统计</AppButton>
        <span class="toolbar__spacer" />
        <SourceTag kind="live" />
      </div>

      <StateBlock
        v-if="frequencyError"
        kind="error"
        title="频率统计失败"
        :detail="frequencyError"
      >
        <AppButton size="sm" @click="loadFrequency(true)">重试</AppButton>
      </StateBlock>

      <div v-else class="grid">
        <SurfacePanel class="col-8" title="前区出现次数" :meta="`最近 ${periods} 期`">
          <ChartFrame
            :option="frequencyChart"
            :height="300"
            :loading="frequencyLoading"
            :empty="!frequencyChart && !frequencyLoading"
            empty-text="没有可绘制的数据"
            aria-label="前区每个号码在窗口内的出现次数"
          />
        </SurfacePanel>
        <SurfacePanel class="col-4" title="后区出现次数" :meta="`最近 ${periods} 期`">
          <ChartFrame
            :option="backFrequencyChart"
            :height="300"
            :loading="frequencyLoading"
            :empty="!backFrequencyChart && !frequencyLoading"
            empty-text="没有可绘制的数据"
            aria-label="后区每个号码在窗口内的出现次数"
          />
        </SurfacePanel>
      </div>
    </template>

    <!-- 冷热 -->
    <template v-else-if="tab === 'hot-cold'">
      <div class="toolbar">
        <label class="field field--inline">
          <span class="field__label">统计窗口</span>
          <input v-model.number="analysisForm.periods" class="input input--sm num" type="number" min="50" max="2748" />
          <span class="field__hint">期</span>
        </label>
        <AppButton size="sm" :loading="hotColdLoading" @click="applyPeriods">重新统计</AppButton>
        <span class="toolbar__spacer" />
        <SourceTag kind="live" />
      </div>

      <StateBlock
        v-if="hotColdError"
        kind="error"
        title="冷热统计失败"
        :detail="hotColdError"
      >
        <AppButton size="sm" @click="loadHotCold(true)">重试</AppButton>
      </StateBlock>

      <div v-else class="grid">
        <SurfacePanel class="col-6" title="前区" :meta="`最近 ${periods} 期`">
          <StateBlock
            v-if="hotColdLoading && !hotCold"
            kind="loading"
            title="正在统计"
            compact
          />
          <div v-else-if="hotCold" class="hc">
            <div class="hc__group">
              <span class="label">热号</span>
              <div class="balls">
                <TicketBall v-for="n in hotCold.front_hot" :key="`fh-${n}`" :n="n" area="front" state="hit" />
              </div>
            </div>
            <div class="hc__group">
              <span class="label">冷号</span>
              <div class="balls">
                <TicketBall v-for="n in hotCold.front_cold" :key="`fc-${n}`" :n="n" area="front" />
              </div>
            </div>
          </div>
        </SurfacePanel>

        <SurfacePanel class="col-6" title="后区" :meta="`最近 ${periods} 期`">
          <StateBlock
            v-if="hotColdLoading && !hotCold"
            kind="loading"
            title="正在统计"
            compact
          />
          <div v-else-if="hotCold" class="hc">
            <div class="hc__group">
              <span class="label">热号</span>
              <div class="balls">
                <TicketBall v-for="n in hotCold.back_hot" :key="`bh-${n}`" :n="n" area="back" state="hit" />
              </div>
            </div>
            <div class="hc__group">
              <span class="label">冷号</span>
              <div class="balls">
                <TicketBall v-for="n in hotCold.back_cold" :key="`bc-${n}`" :n="n" area="back" />
              </div>
            </div>
          </div>
        </SurfacePanel>
      </div>
    </template>

    <!-- 遗漏 -->
    <template v-else-if="tab === 'missing'">
      <div class="toolbar">
        <label class="field field--inline">
          <span class="field__label">统计窗口</span>
          <input v-model.number="analysisForm.periods" class="input input--sm num" type="number" min="50" max="2748" />
          <span class="field__hint">期</span>
        </label>
        <AppButton size="sm" :loading="missingLoading" @click="applyPeriods">重新统计</AppButton>
        <span class="toolbar__spacer" />
        <SourceTag kind="live" />
      </div>

      <StateBlock v-if="missingError" kind="error" title="遗漏统计失败" :detail="missingError">
        <AppButton size="sm" @click="loadMissing(true)">重试</AppButton>
      </StateBlock>

      <div v-else class="grid">
        <SurfacePanel class="col-6" title="前区遗漏" meta="当前连续未出期数">
          <div class="table-wrap">
            <table class="table table--compact">
              <thead>
                <tr>
                  <th scope="col">号码</th>
                  <th scope="col" class="num-col">遗漏</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in missingRows.front" :key="`mf-${row.n}`">
                  <td><TicketBall :n="row.n" area="front" size="sm" /></td>
                  <td class="num-col num">{{ row.value }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </SurfacePanel>

        <SurfacePanel class="col-6" title="后区遗漏" meta="当前连续未出期数">
          <div class="table-wrap">
            <table class="table table--compact">
              <thead>
                <tr>
                  <th scope="col">号码</th>
                  <th scope="col" class="num-col">遗漏</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in missingRows.back" :key="`mb-${row.n}`">
                  <td><TicketBall :n="row.n" area="back" size="sm" /></td>
                  <td class="num-col num">{{ row.value }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </SurfacePanel>
      </div>
    </template>

    <!-- 走势 -->
    <template v-else>
      <div class="toolbar">
        <label class="field field--inline">
          <span class="field__label">统计窗口</span>
          <input v-model.number="analysisForm.periods" class="input input--sm num" type="number" min="50" max="2748" />
          <span class="field__hint">期</span>
        </label>
        <AppButton size="sm" :loading="trendLoading" @click="applyPeriods">重新统计</AppButton>
        <span class="toolbar__spacer" />
        <SourceTag kind="live" />
      </div>

      <StateBlock v-if="trendError" kind="error" title="走势读取失败" :detail="trendError">
        <AppButton size="sm" @click="loadTrend(true)">重试</AppButton>
      </StateBlock>

      <SurfacePanel v-else title="前区号码走势" :meta="`最近 ${periods} 期 · 每点是一期中的一个号码`">
        <ChartFrame
          :option="trendChart"
          :height="360"
          :loading="trendLoading"
          :empty="!trendChart && !trendLoading"
          empty-text="没有可绘制的数据"
          aria-label="最近各期前区号码分布"
        />
      </SurfacePanel>
    </template>
  </div>
</template>

<style scoped>
.toolbar--search {
  margin-bottom: var(--s-3);
}

.toolbar--search .input {
  max-width: 340px;
}

.field--inline {
  display: flex;
  align-items: center;
  gap: var(--s-2);
}

.field--inline .input {
  width: 84px;
}

.pager {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: var(--s-3);
  margin-top: var(--s-3);
}

.hc {
  display: flex;
  flex-direction: column;
  gap: var(--s-4);
}

.hc__group {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.balls {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.table-wrap {
  overflow-x: auto;
  max-height: 420px;
}

.num-col {
  text-align: right;
}

@media (max-width: 760px) {
  .toolbar--search .input {
    max-width: none;
  }
}
</style>