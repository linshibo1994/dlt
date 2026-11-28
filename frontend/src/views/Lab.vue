<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useMessage } from 'naive-ui'
import {
  AppButton,
  MetricBlock,
  SegmentedControl,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall,
  ToggleSwitch
} from '@/components/ui'
import { getTestingOptions, streamTesting } from '@/api/testing'
import type {
  SseCompleteEvent,
  SseProgressEvent,
  SseWinningEvent,
  TestingOptions,
  TestingRunParams
} from '@/types/testing'
import { formatRate } from '@/lib/format'
import type { SegOption } from '@/components/ui/types'

const message = useMessage()

const options = ref<TestingOptions | null>(null)
const optionsLoading = ref(false)
const optionsError = ref<string | null>(null)

const running = ref(false)
const startedAt = ref<number | null>(null)
const elapsed = ref(0)
let timer: number | null = null

const logs = ref<Array<{ time: string; level: string; message: string }>>([])
const progress = ref<SseProgressEvent | null>(null)
const progressCount = ref(0)
const winnings = ref<SseWinningEvent[]>([])
const complete = ref<SseCompleteEvent | null>(null)
const streamError = ref<string | null>(null)

let stream: { close: () => void } | null = null

const strategyOptions: SegOption[] = [
  { label: '随机', value: 'random', hint: '随机抽期' },
  { label: '渐进', value: 'progressive', hint: '按期递增' }
]

const form = reactive<TestingRunParams>({
  methods: [],
  strategy: 'random',
  target_prize: 'any',
  periods_start: 100,
  periods_end: 500,
  count_start: 1,
  count_end: 5,
  max_tests: 20,
  parallel: false,
  workers: 2,
  seed: null,
  target_issue: null,
  progressive_step: 50,
  timeout_seconds: 120,
  retries: 1
})

function setStrategy(value: string) {
  form.strategy = value === 'progressive' ? 'progressive' : 'random'
}

const canStart = computed(
  () => !running.value && form.methods.length > 0 && form.max_tests > 0
)

const stats = computed(() => complete.value?.stats ?? null)

function clampNumber(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, Math.round(value)))
}

function toggleMethod(id: string) {
  form.methods = form.methods.includes(id)
    ? form.methods.filter(item => item !== id)
    : [...form.methods, id]
}

function pushLog(message: string, level = 'info') {
  const time = new Date().toLocaleTimeString('zh-CN', { hour12: false })
  logs.value = [...logs.value.slice(-199), { time, level, message }]
}

function startTimer() {
  startedAt.value = Date.now()
  elapsed.value = 0
  if (timer) window.clearInterval(timer)
  timer = window.setInterval(() => {
    if (startedAt.value) elapsed.value = Date.now() - startedAt.value
  }, 250)
}

function stopTimer() {
  if (timer) {
    window.clearInterval(timer)
    timer = null
  }
}

function resetOutput() {
  logs.value = []
  progress.value = null
  progressCount.value = 0
  winnings.value = []
  complete.value = null
  streamError.value = null
}

function start() {
  if (!canStart.value) return
  resetOutput()
  running.value = true
  startTimer()
  pushLog(`开始：${form.methods.length} 个算法 × ${form.max_tests} 次测试`)

  stream = streamTesting(
    {
      ...form,
      methods: [...form.methods]
    },
    {
      onLog: event => pushLog(event.message, event.level),
      onProgress: event => {
        progress.value = event
        progressCount.value += 1
      },
      onWinning: event => {
        winnings.value = [...winnings.value.slice(-99), event]
        pushLog(
          `命中：${event.method} · ${event.issue} 期 · ${event.prize_level} 级`
        )
      },
      onComplete: payload => {
        complete.value = payload
        running.value = false
        stopTimer()
        if (payload.success === false) {
          pushLog(payload.message ?? '后端报告失败', 'error')
          message.warning(payload.message ?? '测试失败')
        } else {
          pushLog('测试完成')
          message.success('测试完成')
        }
      },
      onError: detail => {
        // 正常结束时后端会关闭连接，这里只在尚未完成时视为异常
        streamError.value = detail
        running.value = false
        stopTimer()
      }
    }
  )
}

function stop() {
  stream?.close()
  stream = null
  running.value = false
  stopTimer()
  pushLog('已断开推送（服务端可能仍在执行）', 'warn')
}

onMounted(async () => {
  optionsLoading.value = true
  optionsError.value = null
  try {
    options.value = await getTestingOptions()
    if (options.value.target_prizes?.length) {
      form.target_prize = options.value.target_prizes[0] ?? ''
    }
    form.methods = options.value.methods.slice(0, 3).map(item => item.id)
  } catch (error) {
    optionsError.value = (error as { message?: string }).message ?? '读取失败'
  } finally {
    optionsLoading.value = false
  }
})

function reloadPage() {
  window.location.reload()
}

onBeforeUnmount(() => {
  stream?.close()
  stopTimer()
})
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">实验室</h2>
        <p class="page-sub">
          用后端真实的测试引擎批量对奖。进度来自 SSE 流，命中记录逐条落地，不做动画模拟。
        </p>
      </div>
      <div class="page-actions">
        <AppButton v-if="running" variant="danger" @click="stop">停止</AppButton>
        <AppButton v-else variant="primary" :disabled="!canStart" @click="start">
          开始测试
        </AppButton>
      </div>
    </header>

    <StateBlock
      v-if="optionsError"
      kind="error"
      title="读不到测试选项"
      :detail="optionsError"
    >
      <AppButton size="sm" @click="reloadPage">刷新页面</AppButton>
    </StateBlock>

    <SurfacePanel v-else title="测试设置" meta="参数会原样发送给后端">
      <StateBlock v-if="optionsLoading" kind="loading" title="正在读取可测算法" compact />

      <template v-else-if="options">
        <div class="lab-form">
          <label class="field">
            <span class="field__label">策略</span>
            <SegmentedControl
              :options="strategyOptions"
              :model-value="form.strategy"
              aria-label="测试策略"
              size="sm"
              @update:model-value="setStrategy"
            />
          </label>

          <label class="field">
            <span class="field__label">目标奖级</span>
            <select v-model="form.target_prize" class="input input--sm">
              <option v-for="prize in options.target_prizes" :key="prize" :value="prize">
                {{ prize }}
              </option>
            </select>
          </label>

          <label class="field">
            <span class="field__label">期数范围</span>
            <div class="pair">
              <input
                v-model.number="form.periods_start"
                class="input input--sm num"
                type="number"
                min="50"
                max="2748"
              />
              <span class="dim">→</span>
              <input
                v-model.number="form.periods_end"
                class="input input--sm num"
                type="number"
                min="50"
                max="2748"
              />
            </div>
            <span class="field__hint">每组模拟使用多少期历史</span>
          </label>

          <label class="field">
            <span class="field__label">注数范围</span>
            <div class="pair">
              <input
                v-model.number="form.count_start"
                class="input input--sm num"
                type="number"
                min="1"
                max="20"
              />
              <span class="dim">→</span>
              <input
                v-model.number="form.count_end"
                class="input input--sm num"
                type="number"
                min="1"
                max="20"
              />
            </div>
          </label>

          <label class="field">
            <span class="field__label">测试次数</span>
            <input
              v-model.number="form.max_tests"
              class="input input--sm num"
              type="number"
              min="1"
              max="500"
            />
            <span class="field__hint">次数越多越慢</span>
          </label>

          <label class="field">
            <span class="field__label">并发 worker</span>
            <input
              v-model.number="form.workers"
              class="input input--sm num"
              type="number"
              min="1"
              max="8"
            />
          </label>

          <label class="field">
            <span class="field__label">随机种子</span>
            <input
              v-model.number="form.seed"
              class="input input--sm num"
              type="number"
              placeholder="留空 = 随机"
            />
          </label>

          <div class="field">
            <span class="field__label">并行执行</span>
            <ToggleSwitch v-model="form.parallel" label="多个 worker 同时跑" />
          </div>
        </div>

        <div class="rule rule--dash" />

        <div class="lab-methods">
          <span class="label">算法（{{ form.methods.length }} 已选）</span>
          <div class="chips">
            <button
              v-for="item in options.methods"
              :key="item.id"
              type="button"
              class="chip"
              :class="{ 'chip--on': form.methods.includes(item.id) }"
              @click="toggleMethod(item.id)"
            >
              {{ item.name }}
            </button>
          </div>
        </div>
      </template>

      <template #footer>
        <span class="caption">
          测试只读历史数据；停止只断开推送，服务端可能继续执行。
        </span>
        <span class="toolbar__spacer" />
        <AppButton
          variant="primary"
          :loading="running"
          :disabled="!canStart"
          @click="start"
        >
          {{ running ? '正在运行' : '开始测试' }}
        </AppButton>
      </template>
    </SurfacePanel>

    <div class="grid block-gap">
      <SurfacePanel class="col-4" tone="stub" title="进度">
        <template #actions>
          <SourceTag kind="live" />
        </template>

        <div class="lab-metrics">
          <MetricBlock label="已收进度" :value="String(progressCount)" size="md" />
          <MetricBlock
            label="已命中"
            :value="String(winnings.length)"
            size="md"
            tone="stamp"
          />
          <MetricBlock label="耗时" :value="`${(elapsed / 1000).toFixed(1)}`" unit="s" size="md" />
        </div>

        <div class="rule rule--dash" />

        <div v-if="progress" class="progress-detail">
          <div class="progress-detail__row">
            <span class="label">当前算法</span>
            <span>{{ progress.method }}</span>
          </div>
          <div class="progress-detail__row">
            <span class="label">期数</span>
            <span class="num">{{ progress.periods }}</span>
          </div>
          <div v-if="progress.attempt" class="progress-detail__row">
            <span class="label">第几次</span>
            <span class="num">{{ progress.attempt }}/{{ progress.total }}</span>
          </div>
        </div>
        <p v-else class="note">还没有收到进度事件。</p>

        <template v-if="stats">
          <div class="rule rule--dash" />
          <div class="stats">
            <div class="stats__row">
              <span class="label">测试次数</span>
              <span class="num">{{ stats.total_tests }}</span>
            </div>
            <div class="stats__row">
              <span class="label">命中次数</span>
              <span class="num">{{ stats.winning_tests }}</span>
            </div>
            <div class="stats__row">
              <span class="label">命中率</span>
              <span class="num strong">{{ formatRate(stats.winning_rate) }}</span>
            </div>
          </div>
          <p class="note">
            命中率只说明这几次测试里对上了目标奖级，不代表未来概率。
          </p>
        </template>
      </SurfacePanel>

      <SurfacePanel class="col-8" title="命中记录" :meta="`${winnings.length} 条`">
        <StateBlock
          v-if="!winnings.length"
          kind="empty"
          :title="running ? '运行中，暂无命中' : '还没有命中记录'"
          detail="命中后这里会逐条出现，包含预测号与开奖号。"
          compact
        />

        <div v-else class="win-list">
          <article v-for="(item, index) in winnings.slice(-12).reverse()" :key="index" class="win">
            <header class="win__head">
              <span class="strong">{{ item.method }}</span>
              <span class="caption num">{{ item.issue }} 期 · {{ item.date }}</span>
              <span class="chip chip--stamp">{{ item.prize_level }}</span>
            </header>
            <div class="win__rows">
              <div class="win__row">
                <span class="label">预测</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in item.predicted_fronts"
                    :key="`pf-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                    :state="item.winning_fronts.includes(n) ? 'hit' : 'idle'"
                  />
                  <TicketBall
                    v-for="n in item.predicted_backs"
                    :key="`pb-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                    :state="item.winning_backs.includes(n) ? 'hit' : 'idle'"
                  />
                </div>
              </div>
              <div class="win__row">
                <span class="label">开奖</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in item.winning_fronts"
                    :key="`wf-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                  />
                  <TicketBall
                    v-for="n in item.winning_backs"
                    :key="`wb-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                  />
                </div>
              </div>
            </div>
          </article>
        </div>
      </SurfacePanel>
    </div>

    <StateBlock
      v-if="streamError && !complete"
      kind="error"
      title="流式连接中断"
      :detail="streamError"
      class="block-gap"
    />

    <SurfacePanel class="block-gap" title="运行日志" meta="最多保留 200 条">
      <div v-if="!logs.length" class="note">还没有日志。</div>
      <ol v-else class="logs">
        <li v-for="(item, index) in logs.slice(-80)" :key="index" :data-level="item.level">
          <span class="num logs__time">{{ item.time }}</span>
          <span>{{ item.message }}</span>
        </li>
      </ol>
    </SurfacePanel>
  </div>
</template>

<style scoped>
.lab-form {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--s-4);
}

.pair {
  display: flex;
  align-items: center;
  gap: var(--s-2);
}

.pair .input {
  width: 72px;
}

.lab-methods {
  margin-top: var(--s-3);
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: var(--s-2);
}

.block-gap {
  margin-top: var(--s-5);
}

.lab-metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s-3);
}

.progress-detail {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.progress-detail__row,
.stats__row {
  display: flex;
  justify-content: space-between;
  gap: var(--s-3);
  font-size: var(--fs-13);
}

.stats {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.win-list {
  display: flex;
  flex-direction: column;
  gap: var(--s-3);
}

.win {
  border: 1px solid var(--rule-hair);
  padding: var(--s-3);
  background: var(--paper-2);
}

.win__head {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  flex-wrap: wrap;
  margin-bottom: var(--s-2);
}

.win__rows {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.win__row {
  display: flex;
  align-items: center;
  gap: var(--s-3);
}

.balls {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
}

.logs {
  list-style: none;
  margin: 0;
  padding: 0;
  max-height: 260px;
  overflow-y: auto;
  font-size: var(--fs-12);
}

.logs li {
  display: flex;
  gap: var(--s-3);
  padding: 3px 0;
  border-bottom: 1px solid var(--rule-hair);
  color: var(--text-2);
}

.logs li[data-level='error'] {
  color: var(--stamp);
}

.logs li[data-level='warn'] {
  color: var(--ochre);
}

.logs__time {
  color: var(--text-4);
  white-space: nowrap;
}

@media (max-width: 1180px) {
  .lab-form {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 760px) {
  .lab-form {
    grid-template-columns: 1fr;
  }
}
</style>