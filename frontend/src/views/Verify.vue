<script setup lang="ts">
import { computed, onMounted, reactive, ref } from 'vue'
import { useMessage } from 'naive-ui'
import {
  AppButton,
  ChartFrame,
  SegmentedControl,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall
} from '@/components/ui'
import { getEvaluationSummary } from '@/api/evaluation'
import { executeBatchComparison } from '@/api/compare'
import { getHistoryData } from '@/api/data'
import { usePredictStore } from '@/stores/predict'
import { useSettingsStore } from '@/stores/settings'
import { readEvalSnapshot, saveEvalSnapshot } from '@/lib/evalCache'
import { formatDateTime, formatDuration, formatRate, relativeTime } from '@/lib/format'
import { useChartTheme, axisLabelStyle, splitLineStyle, tooltipStyle } from '@/lib/chart'
import type { CompareRecord, CompareResponseData, EvaluationSummary } from '@/types'
import type { EChartsCoreOption } from '@/lib/echarts'
import type { SegOption } from '@/components/ui/types'

const message = useMessage()
const predict = usePredictStore()
const settings = useSettingsStore()
const theme = useChartTheme()

const tabOptions: SegOption[] = [
  { label: '算法回测', value: 'walk', hint: '逐期滚动核对' },
  { label: '单期复盘', value: 'one', hint: '看一眼某期的对错' }
]
const tab = ref<'walk' | 'one'>('walk')

function setTab(value: string) {
  tab.value = value === 'one' ? 'one' : 'walk'
}

/* ------------------------------- 回测 ------------------------------- */

const evalLoading = ref(false)
const evalError = ref<string | null>(null)
const summary = ref<EvaluationSummary | null>(null)
const evalMethods = ref<string[]>([...settings.state.defaultMethods])
const evalForm = reactive({
  issues: settings.state.verifyIssues,
  seed: settings.state.verifySeed
})

const cachedSnapshot = readEvalSnapshot()

const ranked = computed(() => {
  if (!summary.value) return []
  return [...summary.value.methods].sort((a, b) => {
    if (a.ok !== b.ok) return a.ok ? -1 : 1
    return b.front_ge3_rate - a.front_ge3_rate
  })
})

const baseline = computed(() => summary.value?.baseline ?? null)

const lift = (rate: number) => {
  if (!baseline.value || baseline.value.front_ge3_rate <= 0) return null
  return rate / baseline.value.front_ge3_rate
}

const evalChart = computed<EChartsCoreOption | null>(() => {
  if (!summary.value) return null
  const rows = ranked.value.filter(item => item.ok).slice(0, 12)
  if (!rows.length) return null
  return {
    grid: { left: 96, right: 24, top: 24, bottom: 32 },
    xAxis: {
      type: 'value',
      axisLabel: { ...axisLabelStyle(theme.value), formatter: (v: number) => `${(v * 100).toFixed(1)}%` },
      splitLine: splitLineStyle(theme.value)
    },
    yAxis: {
      type: 'category',
      data: rows.map(item => item.name || item.method),
      axisLabel: axisLabelStyle(theme.value),
      axisLine: { lineStyle: { color: theme.value.axis } }
    },
    tooltip: {
      ...tooltipStyle(theme.value),
      formatter: (params: unknown) => {
        const list = params as Array<{ name: string; value: number }>
        const item = list[0]
        if (!item) return ''
        return `${item.name}<br/>前区命中≥3：${(item.value * 100).toFixed(2)}%`
      }
    },
    series: [
      {
        type: 'bar',
        data: rows.map(item => item.front_ge3_rate),
        barWidth: 10,
        itemStyle: { color: theme.value.c1 },
        markLine: baseline.value
          ? {
              silent: true,
              symbol: 'none',
              lineStyle: { color: theme.value.stamp, type: 'dashed', width: 1 },
              label: {
                formatter: `随机 ${(baseline.value.front_ge3_rate * 100).toFixed(2)}%`,
                color: theme.value.stamp,
                fontFamily: theme.value.mono,
                fontSize: 11
              },
              data: [{ xAxis: baseline.value.front_ge3_rate }]
            }
          : undefined
      }
    ]
  }
})

async function runEvaluation(force = false) {
  if (!evalMethods.value.length) {
    message.warning('至少选一个算法')
    return
  }
  evalLoading.value = true
  evalError.value = null
  try {
    const seed = evalForm.seed.trim() === '' ? undefined : Number(evalForm.seed)
    const data = await getEvaluationSummary({
      methods: evalMethods.value,
      issues: evalForm.issues,
      seed: Number.isFinite(seed) ? (seed as number) : undefined,
      refresh: force
    })
    summary.value = data
    saveEvalSnapshot(data)
    settings.update({ verifyIssues: evalForm.issues, verifySeed: evalForm.seed })
    message.success(
      `完成 ${data.issues} 期回测 · ${data.methods.length} 个算法 · ${formatDuration(
        data.elapsed_ms
      )}`
    )
  } catch (error) {
    evalError.value = (error as { message?: string }).message ?? '回测失败'
  } finally {
    evalLoading.value = false
  }
}

function toggleEvalMethod(method: string) {
  evalMethods.value = evalMethods.value.includes(method)
    ? evalMethods.value.filter(item => item !== method)
    : [...evalMethods.value, method]
}

/* ------------------------------ 单期复盘 ------------------------------ */

const compareLoading = ref(false)
const compareError = ref<string | null>(null)
const compareResult = ref<CompareResponseData | null>(null)
const compareResultB = ref<CompareResponseData | null>(null)
const issueOptions = ref<string[]>([])
const issueLoading = ref(false)

const compareForm = reactive({
  target_issue: '',
  method: 'markov',
  method_b: '',
  periods: 500,
  times: 10,
  random_periods: false
})

/** 每个算法的命中概况。用同一期、同期数各自独立抽样，所以只能看分布，不能当胜负判决。 */
function summarize(result: CompareResponseData | null) {
  const records = result?.records ?? []
  if (!records.length) return null
  const sum = (get: (r: CompareRecord) => number) => records.reduce((acc, r) => acc + get(r), 0)
  const prizes = records.filter(r => r.prize_level).length
  return {
    rounds: records.length,
    avgFront: sum(r => r.front_hits) / records.length,
    maxFront: Math.max(...records.map(r => r.front_hits)),
    avgBack: sum(r => r.back_hits) / records.length,
    prizes,
    prizeRate: prizes / records.length
  }
}

const compareSummaryA = computed(() => summarize(compareResult.value))
const compareSummaryB = computed(() => summarize(compareResultB.value))
const compareMethodName = computed(
  () => predict.algorithms.find(item => item.id === compareForm.method)?.name ?? compareForm.method
)
const compareMethodNameB = computed(
  () => predict.algorithms.find(item => item.id === compareForm.method_b)?.name ?? compareForm.method_b
)

const compareChart = computed<EChartsCoreOption | null>(() => {
  const records = compareResult.value?.records ?? []
  if (!records.length) return null
  const bRecords = compareResultB.value?.records ?? []
  const compareSeries = [
    {
      type: 'line' as const,
      name: `${compareMethodName.value} 前区命中`,
      data: records.map(record => record.front_hits),
      symbolSize: 4,
      lineStyle: { width: 1.5, color: theme.value.c1 },
      itemStyle: { color: theme.value.c1 },
      markLine: {
        silent: true,
        symbol: 'none',
        label: {
          formatter: '随机期望 0.71',
          ...axisLabelStyle(theme.value)
        },
        lineStyle: { color: theme.value.axis, type: 'dashed' as const },
        data: [{ yAxis: 0.714 }]
      }
    },
    ...(bRecords.length
      ? [
          {
            type: 'line' as const,
            name: `${compareMethodNameB.value} 前区命中`,
            data: bRecords.map(record => record.front_hits),
            symbolSize: 4,
            lineStyle: { width: 1.5, color: theme.value.c3 },
            itemStyle: { color: theme.value.c3 }
          }
        ]
      : [])
  ]
  return {
    grid: { left: 48, right: 24, top: 24, bottom: 32 },
    xAxis: {
      type: 'category',
      data: records.map((_, index) => String(index + 1)),
      name: '轮次',
      nameTextStyle: axisLabelStyle(theme.value),
      axisLabel: axisLabelStyle(theme.value),
      axisLine: { lineStyle: { color: theme.value.axis } }
    },
    yAxis: {
      type: 'value',
      minInterval: 1,
      max: 5,
      axisLabel: axisLabelStyle(theme.value),
      splitLine: splitLineStyle(theme.value)
    },
    tooltip: { ...tooltipStyle(theme.value), trigger: 'axis' },
    series: bRecords.length ? compareSeries : [
      {
        type: 'bar',
        name: '前区命中',
        data: records.map(record => record.front_hits),
        barWidth: 12,
        itemStyle: { color: theme.value.c1 }
      },
      {
        type: 'bar',
        name: '后区命中',
        data: records.map(record => record.back_hits),
        barWidth: 12,
        itemStyle: { color: theme.value.c2 }
      }
    ]
  }
})

async function loadIssues() {
  issueLoading.value = true
  try {
    const page = await getHistoryData({ page: 1, pageSize: 40 })
    issueOptions.value = page.records.map(item => item.issue)
    if (!compareForm.target_issue && issueOptions.value.length) {
      compareForm.target_issue = issueOptions.value[0] ?? ''
    }
  } catch {
    issueOptions.value = []
  } finally {
    issueLoading.value = false
  }
}

async function runCompare() {
  if (!compareForm.target_issue) {
    message.warning('先选一期目标期号')
    return
  }
  compareLoading.value = true
  compareError.value = null
  compareResultB.value = null
  try {
    const runOne = (method: string) =>
      executeBatchComparison({
        target_issue: compareForm.target_issue,
        method,
        periods: compareForm.periods,
        times: compareForm.times,
        random_periods: compareForm.random_periods
      })
    const withB = compareForm.method_b && compareForm.method_b !== compareForm.method
    const [a, b] = await Promise.all([runOne(compareForm.method), withB ? runOne(compareForm.method_b) : Promise.resolve(null)])
    compareResult.value = a
    compareResultB.value = b
    message.success(
      withB
        ? `完成两组各 ${a.records.length} 轮复盘`
        : `完成 ${a.records.length} 轮对比`
    )
  } catch (error) {
    compareError.value = (error as { message?: string }).message ?? '对比失败'
  } finally {
    compareLoading.value = false
  }
}

const prizeText = (record: CompareRecord) => {
  if (!record.prize_level) return '未中'
  return record.prize_name || `奖级 ${record.prize_level}`
}

onMounted(async () => {
  await predict.loadAlgorithms()
  if (cachedSnapshot) summary.value = cachedSnapshot.summary
  if (settings.state.verifySeed) evalForm.seed = settings.state.verifySeed
  void loadIssues()
})
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">验证</h2>
        <p class="page-sub">
          用真实开奖逐期核对算法，并把结果放到随机基线旁边看——这才是准确率该有的样子。
        </p>
      </div>
      <div class="page-actions">
        <SegmentedControl
          :options="tabOptions"
          :model-value="tab"
          aria-label="验证方式"
          @update:model-value="setTab"
        />
      </div>
    </header>

    <!-- 算法回测 -->
    <template v-if="tab === 'walk'">
      <div class="grid">
        <SurfacePanel class="col-8" title="回测设置" meta="滚动窗口：每期只用该期之前的数据">
          <div class="walk-form">
            <label class="field">
              <span class="field__label">回测窗口</span>
              <input
                v-model.number="evalForm.issues"
                class="input input--sm num"
                type="number"
                min="20"
                max="120"
              />
              <span class="field__hint">20–120 期，越大越慢</span>
            </label>
            <label class="field">
              <span class="field__label">随机种子</span>
              <input
                v-model="evalForm.seed"
                class="input input--sm num"
                type="text"
                inputmode="numeric"
                placeholder="留空 = 随机"
              />
              <span class="field__hint">固定种子可复现</span>
            </label>
          </div>

          <div class="rule rule--dash" />

          <div class="method-picker">
            <span class="label">参与回测的算法</span>
            <div class="method-picker__list">
              <button
                v-for="item in predict.algorithms"
                :key="item.id"
                type="button"
                class="chip"
                :class="{ 'chip--on': evalMethods.includes(item.id) }"
                :disabled="item.supports_backtest === false"
                :title="item.supports_backtest === false ? '后端标记为不支持回测' : item.description"
                @click="toggleEvalMethod(item.id)"
              >
                {{ item.name }}
              </button>
            </div>
          </div>

          <template #footer>
            <AppButton
              variant="stamp"
              :loading="evalLoading"
              :disabled="!evalMethods.length"
              @click="runEvaluation(false)"
            >
              开始回测
            </AppButton>
            <AppButton variant="quiet" :loading="evalLoading" @click="runEvaluation(true)">
              忽略缓存重算
            </AppButton>
            <span v-if="summary" class="caption">
              上次 {{ formatDateTime(new Date(cachedSnapshot?.savedAt ?? Date.now()).toISOString()) }}
            </span>
          </template>
        </SurfacePanel>

        <SurfacePanel class="col-4" tone="stub" title="随机基线" meta="超几何分布，精确计算">
          <template #actions>
            <SourceTag kind="derived" />
          </template>

          <StateBlock
            v-if="!baseline"
            kind="empty"
            title="跑一次回测后显示"
            detail="基线来自后端按 35 选 5 / 12 选 2 的精确概率，不是估算。"
            compact
          />

          <div v-else class="baseline">
            <div class="baseline__row">
              <span class="label">前区命中 ≥ 3 的概率</span>
              <strong class="num band">{{ formatRate(baseline.front_ge3_rate) }}</strong>
            </div>
            <div class="baseline__row">
              <span class="label">前区平均命中</span>
              <span class="num">{{ baseline.front_avg.toFixed(2) }} 个</span>
            </div>
            <div class="baseline__row">
              <span class="label">后区命中 ≥ 1 的概率</span>
              <span class="num">{{ formatRate(baseline.back_ge1_rate) }}</span>
            </div>
            <div class="baseline__row">
              <span class="label">后区平均命中</span>
              <span class="num">{{ baseline.back_avg.toFixed(2) }} 个</span>
            </div>
            <p class="note">{{ baseline.note }}</p>
          </div>
        </SurfacePanel>
      </div>

      <StateBlock
        v-if="evalError"
        kind="error"
        title="回测没有完成"
        :detail="evalError"
        class="block-gap"
      >
        <AppButton size="sm" @click="runEvaluation(false)">重试</AppButton>
      </StateBlock>

      <SurfacePanel
        v-if="summary"
        class="block-gap"
        title="结果"
        :meta="`${summary.issues} 期 · ${summary.cached ? '命中后端缓存' : '本次实算'} · ${formatDuration(summary.elapsed_ms)}`"
      >
        <template #actions>
          <SourceTag :kind="summary.cached ? 'cached' : 'live'" />
        </template>

        <div class="table-wrap">
          <table class="table table--compact">
            <thead>
              <tr>
                <th scope="col">算法</th>
                <th scope="col" class="num-col">期数</th>
                <th scope="col" class="num-col">前区均值</th>
                <th scope="col" class="num-col">前区 ≥3</th>
                <th scope="col" class="num-col">相对随机</th>
                <th scope="col" class="num-col">后区均值</th>
                <th scope="col" class="num-col">后区 ≥1</th>
                <th scope="col" class="num-col">任意中奖</th>
                <th scope="col" class="num-col">平均耗时</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in ranked" :key="item.method" :class="{ 'is-muted': !item.ok }">
                <td>
                  <span class="strong">{{ item.name || item.method }}</span>
                  <code class="mono method-id">{{ item.method }}</code>
                  <span v-if="!item.ok" class="chip chip--warn">{{ item.error || '失败' }}</span>
                </td>
                <td class="num-col num">{{ item.tested }}</td>
                <td class="num-col num">{{ item.front_avg.toFixed(2) }}</td>
                <td class="num-col num">
                  {{ formatRate(item.front_ge3_rate) }}
                </td>
                <td class="num-col num">
                  <span v-if="lift(item.front_ge3_rate) !== null">
                    {{ lift(item.front_ge3_rate)!.toFixed(2) }}×
                  </span>
                  <span v-else>—</span>
                </td>
                <td class="num-col num">{{ item.back_avg.toFixed(2) }}</td>
                <td class="num-col num">{{ formatRate(item.back_ge1_rate) }}</td>
                <td class="num-col num">{{ formatRate(item.prize_any_rate) }}</td>
                <td class="num-col num">{{ formatDuration(item.avg_elapsed_ms) }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <ChartFrame
          :option="evalChart"
          :height="320"
          :empty="!evalChart"
          empty-text="没有可绘制的数据"
          aria-label="各算法前区命中率与随机基线对比"
          class="chart-gap"
        />
      </SurfacePanel>

      <StateBlock
        v-else-if="!evalLoading && !evalError"
        kind="empty"
        title="还没有结果"
        detail="选好算法和窗口后点「开始回测」。回测只读历史数据，不会改动任何东西。"
        class="block-gap"
      />
    </template>

    <!-- 单期复盘 -->
    <template v-else>
      <SurfacePanel title="单期复盘" meta="对同一期做多次滚动预测，看命中分布">
        <div class="compare-form">
          <label class="field">
            <span class="field__label">目标期号</span>
            <select v-model="compareForm.target_issue" class="input input--sm">
              <option v-if="issueLoading" value="">读取中…</option>
              <option v-for="issue in issueOptions" :key="issue" :value="issue">{{ issue }}</option>
            </select>
          </label>

          <label class="field">
            <span class="field__label">算法</span>
            <select v-model="compareForm.method" class="input input--sm">
              <option v-for="item in predict.algorithms" :key="item.id" :value="item.id">
                {{ item.name }}
              </option>
            </select>
          </label>

          <label class="field">
            <span class="field__label">对比算法（可选）</span>
            <select v-model="compareForm.method_b" class="input input--sm">
              <option value="">不对比</option>
              <option v-for="item in predict.algorithms" :key="`b-${item.id}`" :value="item.id">
                {{ item.name }}
              </option>
            </select>
          </label>

          <label class="field">
            <span class="field__label">使用期数</span>
            <input v-model.number="compareForm.periods" class="input input--sm num" type="number" min="100" max="2748" />
          </label>

          <label class="field">
            <span class="field__label">重复轮数</span>
            <input v-model.number="compareForm.times" class="input input--sm num" type="number" min="1" max="50" />
          </label>
        </div>

        <template #footer>
          <AppButton variant="stamp" :loading="compareLoading" @click="runCompare">
            开始复盘
          </AppButton>
          <span class="caption">同一期反复预测，用于观察算法在该期上的稳定性。</span>
        </template>
      </SurfacePanel>

      <StateBlock
        v-if="compareError"
        kind="error"
        title="复盘没有完成"
        :detail="compareError"
        class="block-gap"
      />

      <SurfacePanel
        v-if="compareResult && compareSummaryA"
        class="block-gap"
        title="命中概况"
        :meta="compareResultB ? '两组同窗口对照' : '单组'"
      >
        <div class="table-wrap">
          <table class="table table--compact">
            <thead>
              <tr>
                <th scope="col">算法</th>
                <th scope="col" class="num-col">轮数</th>
                <th scope="col" class="num-col">前区均值</th>
                <th scope="col" class="num-col">前区最高</th>
                <th scope="col" class="num-col">后区均值</th>
                <th scope="col" class="num-col">中奖轮数</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{{ compareMethodName }}<code class="mono method-id">{{ compareForm.method }}</code></td>
                <td class="num-col num">{{ compareSummaryA.rounds }}</td>
                <td class="num-col num">{{ compareSummaryA.avgFront.toFixed(2) }}</td>
                <td class="num-col num">{{ compareSummaryA.maxFront }}</td>
                <td class="num-col num">{{ compareSummaryA.avgBack.toFixed(2) }}</td>
                <td class="num-col num">{{ compareSummaryA.prizes }} / {{ compareSummaryA.rounds }}</td>
              </tr>
              <tr v-if="compareSummaryB">
                <td>{{ compareMethodNameB }}<code class="mono method-id">{{ compareForm.method_b }}</code></td>
                <td class="num-col num">{{ compareSummaryB.rounds }}</td>
                <td class="num-col num">{{ compareSummaryB.avgFront.toFixed(2) }}</td>
                <td class="num-col num">{{ compareSummaryB.maxFront }}</td>
                <td class="num-col num">{{ compareSummaryB.avgBack.toFixed(2) }}</td>
                <td class="num-col num">{{ compareSummaryB.prizes }} / {{ compareSummaryB.rounds }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="note">
          随机期望：前区 0.71 个、后区 0.33 个。同窗口对照只说明这批期数上的表现，
          不是算法优劣的定论；轮数越多，波动越小。
        </p>
      </SurfacePanel>

      <SurfacePanel
        v-if="compareResult"
        class="block-gap"
        title="逐轮记录"
        :meta="`${compareResult.records.length} 轮`"
      >
        <div class="table-wrap">
          <table class="table table--compact">
            <thead>
              <tr>
                <th scope="col">轮次</th>
                <th scope="col">期号</th>
                <th scope="col">预测</th>
                <th scope="col">实际</th>
                <th scope="col" class="num-col">前区命中</th>
                <th scope="col" class="num-col">后区命中</th>
                <th scope="col">奖级</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="record in compareResult.records" :key="record.round_number">
                <td class="num">{{ record.round_number }}</td>
                <td class="num">{{ record.issue ?? '—' }}</td>
                <td>
                  <div class="balls">
                    <TicketBall
                      v-for="n in record.predicted_front"
                      :key="`pf-${record.round_number}-${n}`"
                      :n="n"
                      area="front"
                      size="sm"
                      :state="record.actual_front.includes(n) ? 'hit' : 'idle'"
                    />
                    <TicketBall
                      v-for="n in record.predicted_back"
                      :key="`pb-${record.round_number}-${n}`"
                      :n="n"
                      area="back"
                      size="sm"
                      :state="record.actual_back.includes(n) ? 'hit' : 'idle'"
                    />
                  </div>
                </td>
                <td>
                  <div class="balls">
                    <TicketBall
                      v-for="n in record.actual_front"
                      :key="`af-${record.round_number}-${n}`"
                      :n="n"
                      area="front"
                      size="sm"
                    />
                    <TicketBall
                      v-for="n in record.actual_back"
                      :key="`ab-${record.round_number}-${n}`"
                      :n="n"
                      area="back"
                      size="sm"
                    />
                  </div>
                </td>
                <td class="num-col num">{{ record.front_hits }}</td>
                <td class="num-col num">{{ record.back_hits }}</td>
                <td>{{ prizeText(record) }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <ChartFrame
          :option="compareChart"
          :height="260"
          :aria-label="compareResultB ? '两组算法在前区命中数上的逐轮对照' : '每轮命中的前区与后区号码个数'"
          class="chart-gap"
        />
      </SurfacePanel>

      <StateBlock
        v-else-if="!compareLoading && !compareError"
        kind="empty"
        title="还没有复盘结果"
        detail="选一期目标期号，点「开始复盘」。"
        class="block-gap"
      />
    </template>
  </div>
</template>

<style scoped>
.walk-form {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--s-4);
}

.method-picker {
  margin-top: var(--s-3);
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.method-picker__list {
  display: flex;
  flex-wrap: wrap;
  gap: var(--s-2);
}

.baseline {
  display: flex;
  flex-direction: column;
  gap: var(--s-3);
}

.baseline__row {
  display: flex;
  justify-content: space-between;
  gap: var(--s-3);
  align-items: baseline;
  border-bottom: 1px dashed var(--rule-hair);
  padding-bottom: var(--s-2);
}

.band {
  font-size: var(--fs-20);
  color: var(--stamp);
}

.block-gap {
  margin-top: var(--s-5);
}

.table-wrap {
  overflow-x: auto;
}

.num-col {
  text-align: right;
  white-space: nowrap;
}

.method-id {
  margin-left: var(--s-2);
  font-size: var(--fs-11);
  color: var(--text-4);
}

.is-muted {
  color: var(--text-3);
}

.chart-gap {
  margin-top: var(--s-5);
}

.compare-form {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--s-4);
}

.balls {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}

@media (max-width: 1180px) {
  .compare-form {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 760px) {
  .walk-form,
  .compare-form {
    grid-template-columns: 1fr;
  }
}
</style>