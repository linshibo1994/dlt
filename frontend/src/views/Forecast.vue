<script setup lang="ts">
import { computed, onMounted, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useMessage } from 'naive-ui'
import {
  AppButton,
  MetricBlock,
  SegmentedControl,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall
} from '@/components/ui'
import { RECOMMENDED_METHODS, usePredictStore } from '@/stores/predict'
import type { MethodState, RunParams } from '@/stores/predict'
import { useSettingsStore } from '@/stores/settings'
import { formatDuration, formatInt, formatRate } from '@/lib/format'
import type { AlgorithmInfo } from '@/types'
import type { SegOption } from '@/components/ui/types'

const route = useRoute()
const router = useRouter()
const message = useMessage()
const predict = usePredictStore()
const settings = useSettingsStore()

const modeOptions: SegOption[] = [
  { label: '单式', value: 'single', hint: '每注 5+2' },
  { label: '复式', value: 'compound', hint: '多选号，按注数计价' }
]

const missingOptions: SegOption[] = [
  { label: '自动', value: 'auto', hint: '交给后端判断' },
  { label: '基础', value: 'legacy' },
  { label: '增强', value: 'enhanced' }
]

const CATEGORY_ORDER = [
  '传统统计',
  '高级算法',
  '深度学习',
  '智能增强',
  '系统增强',
  '投注策略'
]

const CATEGORY_HINT: Record<string, string> = {
  传统统计: '频率、冷热、遗漏这类可直接解释的统计量',
  高级算法: '马尔可夫链、聚类、九模型等结构模型',
  深度学习: 'LSTM / Transformer / GAN，需要训练，单次较慢',
  智能增强: '多模型集成与自适应权重',
  系统增强: '增强版流程与混合策略',
  投注策略: '复式、胆拖等组合方式，本身不预测号码'
}

const groups = computed(() => {
  const map = new Map<string, AlgorithmInfo[]>()
  for (const item of predict.algorithms) {
    const key = item.category || '其他'
    if (!map.has(key)) map.set(key, [])
    map.get(key)!.push(item)
  }
  const keys = [...map.keys()].sort((a, b) => {
    const ia = CATEGORY_ORDER.indexOf(a)
    const ib = CATEGORY_ORDER.indexOf(b)
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)
  })
  return keys.map(key => ({
    key,
    label: key,
    hint: CATEGORY_HINT[key] ?? '',
    items: map.get(key)!
  }))
})

const progress = computed(() => {
  const total = predict.selected.length
  if (!total) return 0
  return Math.round((predict.settledCount / total) * 100)
})

const canRun = computed(
  () =>
    !predict.running &&
    predict.selected.length > 0 &&
    predict.params.periods >= 100 &&
    predict.params.count >= 1
)

const STATE_TEXT: Record<MethodState, string> = {
  idle: '',
  queued: '排队',
  running: '计算中',
  done: '完成',
  failed: '失败',
  cancelled: '已取消'
}

function stateOf(id: string): { state: MethodState; elapsedMs: number | null } {
  const row = predict.rows[id]
  return { state: row?.state ?? 'idle', elapsedMs: row?.elapsedMs ?? null }
}

const runQuery = computed(() => {
  const p = predict.params
  const query: Record<string, string> = {
    m: predict.selected.join(','),
    p: String(p.periods),
    c: String(p.count),
    bet: p.mode
  }
  if (p.mode === 'compound') {
    query.fc = String(p.frontCount)
    query.bc = String(p.backCount)
  }
  return query
})

function setMode(value: string) {
  predict.setParams({ mode: value === 'compound' ? 'compound' : 'single' })
}

function setMissingMode(value: string) {
  const allowed: RunParams['missingMode'][] = ['auto', 'legacy', 'enhanced']
  if (allowed.includes(value as RunParams['missingMode'])) {
    predict.setParams({ missingMode: value as RunParams['missingMode'] })
  }
}

/** 复式账单：C(前区,5) × C(后区,2)。号码由算法给，不是你在格子里点出来的——
 *  所以这里只算清账，不做涂卡矩阵，避免"看着能选、其实没选"的假交互。 */
const compoundBill = computed(() => {
  const front = combination(predict.params.frontCount, 5)
  const back = combination(predict.params.backCount, 2)
  const each = front * back
  const total = each * Math.max(1, predict.selected.length)
  return { front, back, each, total, cost: total * 2 }
})

function combination(n: number, k: number) {
  if (k > n || k < 0) return 0
  let result = 1
  for (let i = 1; i <= k; i += 1) result = (result * (n - k + i)) / i
  return Math.round(result)
}

function clamp(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, Math.round(value)))
}

function readQuery() {
  const q = route.query
  if (typeof q.m === 'string' && q.m.trim()) {
    predict.setSelection(q.m.split(',').map(s => s.trim()).filter(Boolean))
  }
  const patch: Partial<RunParams> = {}
  if (typeof q.p === 'string') patch.periods = clamp(Number(q.p), 100, 2748)
  if (typeof q.c === 'string') patch.count = clamp(Number(q.c), 1, 10)
  if (q.bet === 'compound') patch.mode = 'compound'
  if (typeof q.fc === 'string') patch.frontCount = clamp(Number(q.fc), 6, 15)
  if (typeof q.bc === 'string') patch.backCount = clamp(Number(q.bc), 3, 12)
  if (Object.keys(patch).length) predict.setParams(patch)
}

function syncQuery() {
  const next = runQuery.value
  const current = route.query
  const same =
    (current.m ?? '') === next.m &&
    (current.p ?? '') === next.p &&
    (current.c ?? '') === next.c &&
    (current.bet ?? '') === next.bet &&
    (current.fc ?? '') === (next.fc ?? '') &&
    (current.bc ?? '') === (next.bc ?? '')
  if (same) return
  router.replace({ query: next })
}

async function startRun() {
  if (!canRun.value) return
  await predict.runAll()
  if (predict.saveState === 'saved' && predict.run) {
    message.success('已生成存证，可随时复核')
  } else if (predict.failedCount > 0) {
    message.warning(`${predict.failedCount} 个算法失败，可单独重试`)
  }
}

function applyRecommended() {
  predict.setSelection([...RECOMMENDED_METHODS])
}

function selectFast() {
  predict.setSelection(
    predict.algorithms.filter(a => a.speed === 'fast').map(a => a.id).slice(0, 6)
  )
}

function detailsOf(details?: Record<string, unknown> | null) {
  if (!details) return []
  return Object.entries(details)
    .filter(([, value]) => value !== null && typeof value !== 'object')
    .slice(0, 10)
    .map(([key, value]) => ({ key, value: String(value) }))
}

onMounted(async () => {
  readQuery()
  await predict.loadAlgorithms()
  if (route.query.autorun === '1') {
    const { autorun: _drop, ...rest } = route.query
    await router.replace({ query: rest })
    void startRun()
  }
})

watch(() => [predict.selected, predict.params], syncQuery, { deep: true })
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">预测</h2>
        <p class="page-sub">
          选算法、定参数、一次出号。每个算法的耗时都真实测量，失败就显示失败。
        </p>
      </div>
      <div class="page-actions">
        <AppButton variant="quiet" size="sm" @click="predict.reset">清空结果</AppButton>
        <AppButton
          v-if="predict.running"
          variant="danger"
          @click="predict.cancelAll"
        >
          取消
        </AppButton>
        <AppButton v-else variant="stamp" :disabled="!canRun" @click="startRun">
          开始预测
        </AppButton>
      </div>
    </header>

    <div class="grid grid--top">
      <div class="col-8 stack">
        <!-- 参数 -->
        <SurfacePanel title="参数" meta="改完立即生效，不需要保存">
          <div class="params">
            <label class="field">
              <span class="field__label">使用期数</span>
              <input
                class="input input--sm num"
                type="number"
                min="100"
                max="2748"
                step="50"
                :value="predict.params.periods"
                @change="
                  predict.setParams({
                    periods: clamp(Number(($event.target as HTMLInputElement).value), 100, 2748)
                  })
                "
              />
              <span class="field__hint">100–2748 期</span>
            </label>

            <label class="field">
              <span class="field__label">每组算法出几注</span>
              <input
                class="input input--sm num"
                type="number"
                min="1"
                max="10"
                :value="predict.params.count"
                @change="
                  predict.setParams({
                    count: clamp(Number(($event.target as HTMLInputElement).value), 1, 10)
                  })
                "
              />
              <span class="field__hint">1–10 注</span>
            </label>

            <div class="field">
              <span class="field__label">投注方式</span>
              <SegmentedControl
                :options="modeOptions"
                :model-value="predict.params.mode"
                aria-label="投注方式"
                size="sm"
                @update:model-value="setMode"
              />
            </div>

            <div class="field">
              <span class="field__label">缺失值处理</span>
              <SegmentedControl
                :options="missingOptions"
                :model-value="predict.params.missingMode"
                aria-label="缺失值处理"
                size="sm"
                @update:model-value="setMissingMode"
              />
            </div>

            <template v-if="predict.params.mode === 'compound'">
              <label class="field">
                <span class="field__label">前区选号</span>
                <input
                  class="input input--sm num"
                  type="number"
                  min="6"
                  max="15"
                  :value="predict.params.frontCount"
                  @change="
                    predict.setParams({
                      frontCount: clamp(Number(($event.target as HTMLInputElement).value), 6, 15)
                    })
                  "
                />
                <span class="field__hint">6–15，后端下限是 6</span>
              </label>
              <label class="field">
                <span class="field__label">后区选号</span>
                <input
                  class="input input--sm num"
                  type="number"
                  min="3"
                  max="12"
                  :value="predict.params.backCount"
                  @change="
                    predict.setParams({
                      backCount: clamp(Number(($event.target as HTMLInputElement).value), 3, 12)
                    })
                  "
                />
                <span class="field__hint">3–12</span>
              </label>

              <p class="compound-bill num">
                C({{ predict.params.frontCount }},5)={{ compoundBill.front }} ×
                C({{ predict.params.backCount }},2)={{ compoundBill.back }} =
                <strong>{{ formatInt(compoundBill.each) }}</strong> 注/算法 ·
                已选 {{ predict.selected.length || 0 }} 个算法 =
                <strong>{{ formatInt(compoundBill.total) }}</strong> 注 ·
                <strong>{{ formatInt(compoundBill.cost) }}</strong> 元
              </p>
              <p class="note compound-note">
                号码由算法在 1–{{ predict.params.frontCount }}／1–{{ predict.params.backCount }}
                的池子里组合出来；这里只把注数和金额算清，不做"帮你涂卡"的假交互。
              </p>
            </template>
          </div>
        </SurfacePanel>

        <!-- 算法 -->
        <SurfacePanel
          title="算法"
          :meta="`已选 ${predict.selected.length} / 共 ${predict.algorithms.length || '—'}`"
        >
          <template #actions>
            <AppButton size="sm" variant="quiet" @click="applyRecommended">推荐三个</AppButton>
            <AppButton size="sm" variant="quiet" @click="selectFast">只选快的</AppButton>
            <AppButton size="sm" variant="quiet" @click="predict.setSelection([])">清空</AppButton>
          </template>

          <StateBlock
            v-if="predict.algorithmsLoading"
            kind="loading"
            title="正在读取算法清单"
            compact
          />
          <StateBlock
            v-else-if="predict.algorithmsError"
            kind="error"
            title="读不到算法清单"
            :detail="predict.algorithmsError"
            compact
          >
            <AppButton size="sm" @click="predict.loadAlgorithms(true)">重试</AppButton>
          </StateBlock>

          <div v-else class="algo-groups">
            <section v-for="group in groups" :key="group.key" class="algo-group">
              <h3 class="algo-group__title">
                {{ group.label }}
                <span class="caption num">{{ group.items.length }}</span>
                <span v-if="group.hint" class="caption algo-group__hint">{{ group.hint }}</span>
              </h3>

              <div
                v-for="item in group.items"
                :key="item.id"
                class="algo"
                :data-on="predict.selected.includes(item.id)"
              >
                <label class="algo__check">
                  <input
                    type="checkbox"
                    :checked="predict.selected.includes(item.id)"
                    :aria-label="`选择算法 ${item.name}`"
                    @change="predict.toggleMethod(item.id)"
                  />
                </label>

                <div class="algo__body">
                  <div class="algo__name">
                    <span>{{ item.name }}</span>
                    <code class="algo__id mono">{{ item.id }}</code>
                    <span v-if="item.needs_training" class="chip chip--warn">需训练</span>
                    <span v-if="item.supports_backtest" class="chip">可回测</span>
                  </div>
                  <p class="algo__desc">{{ item.description || '后端未提供说明' }}</p>
                </div>

                <div class="algo__meta">
                  <span v-if="item.speed" class="chip chip--mono">{{ item.speed }}</span>
                  <span v-if="item.min_periods" class="caption num">
                    最少 {{ item.min_periods }} 期
                  </span>
                </div>

                <div class="algo__state">
                  <span
                    v-if="stateOf(item.id).state !== 'idle'"
                    class="caption"
                    :class="{
                      'is-done': stateOf(item.id).state === 'done',
                      'is-fail': stateOf(item.id).state === 'failed'
                    }"
                  >
                    {{ STATE_TEXT[stateOf(item.id).state] }}
                    <span
                      v-if="stateOf(item.id).elapsedMs !== null"
                      class="num"
                    >
                      · {{ formatDuration(stateOf(item.id).elapsedMs ?? 0) }}
                    </span>
                  </span>
                </div>
              </div>
            </section>
          </div>
        </SurfacePanel>

      </div>

      <!-- 运行单 -->
      <aside class="col-4">
        <SurfacePanel class="run-sheet" tone="stub" framed title="运行单" meta="本次预算与进度">
          <template #actions>
            <SourceTag kind="derived" text="由界面计算" />
          </template>

          <div class="run-metrics">
            <MetricBlock
              label="算法"
              :value="String(predict.selected.length)"
              unit="个"
              size="md"
            />
            <MetricBlock
              label="预计注数"
              :value="formatInt(predict.plannedTickets)"
              unit="注"
              size="md"
            />
            <MetricBlock
              label="预计金额"
              :value="formatInt(predict.plannedCost)"
              unit="元"
              size="md"
              tone="stamp"
            />
          </div>

          <div class="rule rule--dash" />

          <div class="progress" role="progressbar" :aria-valuenow="progress" aria-valuemin="0" aria-valuemax="100">
            <div class="progress__bar" :style="{ width: `${progress}%` }" />
          </div>
          <div class="progress__meta">
            <span class="num">{{ predict.settledCount }}/{{ predict.selected.length }}</span>
            <span class="num">{{ formatDuration(predict.elapsedMs) }}</span>
          </div>

          <ul class="run-facts">
            <li><span class="label">期数</span><span class="num">{{ predict.params.periods }}</span></li>
            <li><span class="label">每组注数</span><span class="num">{{ predict.params.count }}</span></li>
            <li>
              <span class="label">方式</span>
              <span>{{ predict.params.mode === 'compound' ? '复式' : '单式' }}</span>
            </li>
            <li v-if="predict.params.mode === 'compound'">
              <span class="label">选号</span>
              <span class="num">{{ predict.params.frontCount }}+{{ predict.params.backCount }}</span>
            </li>
          </ul>

          <template #footer>
            <AppButton
              v-if="predict.running"
              variant="danger"
              block
              @click="predict.cancelAll"
            >
              取消全部
            </AppButton>
            <AppButton v-else variant="stamp" block :disabled="!canRun" @click="startRun">
              开始预测
            </AppButton>
          </template>
        </SurfacePanel>

        <SurfacePanel
          v-if="predict.saveState !== 'idle'"
          class="receipt"
          tone="flush"
          title="存证"
        >
          <p v-if="predict.saveState === 'saving'" class="caption">正在写入存证…</p>
          <p v-else-if="predict.saveState === 'saved' && predict.run" class="caption">
            已保存 <code class="mono">{{ predict.run.run_id }}</code>
          </p>
          <p v-else-if="predict.saveState === 'failed'" class="caption">
            存证写入失败：{{ predict.persistError }}
          </p>
          <AppButton
            v-if="predict.run"
            size="sm"
            variant="ghost"
            :to="`/run/${predict.run.run_id}`"
          >
            打开存证页
          </AppButton>
        </SurfacePanel>

        <SurfacePanel tone="flush" title="说明" class="hint-panel">
          <ul class="notes">
            <li>每个算法单独发一次请求，最多 3 个并发，互不阻塞。</li>
            <li>失败的行可以只重试它自己，已完成的结果不会被清掉。</li>
            <li>复式按组合数计价（2 元/注），运行前就能看到预算。</li>
          </ul>
        </SurfacePanel>
      </aside>
    </div>

    <!-- 结果 -->
    <section class="results">
      <h2 class="page-title results__title">
        结果
        <SourceTag v-if="predict.run" kind="live" :at="`存证 ${predict.run.run_id.slice(0, 8)}`" />
      </h2>

      <StateBlock
        v-if="!predict.rowList.length"
        kind="empty"
        title="还没有结果"
        detail="左侧选好算法后点「开始预测」。"
      />

      <div v-else class="tickets">
        <SurfacePanel
          v-for="row in predict.rowList"
          :key="row.method"
          :title="row.name"
          :meta="row.elapsedMs !== null ? formatDuration(row.elapsedMs) : '等待'"
          :tone="row.state === 'failed' ? 'stub' : 'paper'"
          framed
        >
          <template #actions>
            <span
              class="chip"
              :class="{
                'chip--on': row.state === 'done',
                'chip--stamp': row.state === 'running'
              }"
            >
              {{ STATE_TEXT[row.state] || '未运行' }}
            </span>
          </template>

          <StateBlock
            v-if="row.state === 'failed'"
            kind="error"
            :title="`${row.name} 失败`"
            :detail="row.error ?? '未知原因'"
            compact
          >
            <AppButton size="sm" @click="predict.retry(row.method)">重试这一个</AppButton>
          </StateBlock>

          <StateBlock
            v-else-if="row.state === 'running' || row.state === 'queued'"
            kind="loading"
            :title="row.state === 'running' ? '正在计算' : '排队中'"
            compact
          />

          <StateBlock
            v-else-if="row.state === 'cancelled'"
            kind="empty"
            title="已取消"
            compact
          >
            <AppButton size="sm" @click="predict.retry(row.method)">重新跑</AppButton>
          </StateBlock>

          <template v-else-if="row.state === 'done'">
            <!-- 复式 -->
            <div v-if="row.compound" class="ticket">
              <div class="ticket__line">
                <span class="label">前区</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in row.compound.front_balls"
                    :key="`cf-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                  />
                </div>
              </div>
              <div class="ticket__line">
                <span class="label">后区</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in row.compound.back_balls"
                    :key="`cb-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                  />
                </div>
              </div>
              <div class="ticket__foot">
                <span class="caption num">
                  {{ formatInt(row.compound.total_combinations ?? 0) }} 注 ·
                  {{ formatInt(row.compound.total_cost ?? 0) }} 元
                </span>
                <span
                  v-if="settings.state.showConfidence && row.compound.confidence != null"
                  class="chip chip--mono"
                  title="模型自评，不是中奖概率"
                >
                  自评 {{ formatRate(row.compound.confidence, 0) }}
                </span>
              </div>
            </div>

            <!-- 单式（可能多注） -->
            <div v-else class="ticket">
              <div
                v-for="(item, index) in row.predictions"
                :key="`${row.method}-${index}`"
                class="ticket__group"
              >
                <span class="ticket__index num" :aria-label="`第 ${index + 1} 注`">
                  {{ index + 1 }}
                </span>
                <div class="balls">
                  <TicketBall
                    v-for="n in item.front_balls"
                    :key="`f-${index}-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                  />
                  <span class="ticket__plus">+</span>
                  <TicketBall
                    v-for="n in item.back_balls"
                    :key="`b-${index}-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                  />
                </div>
                <span
                  v-if="settings.state.showConfidence && item.confidence != null"
                  class="chip chip--mono"
                  title="模型自评，不是中奖概率"
                >
                  {{ formatRate(item.confidence, 0) }}
                </span>
              </div>

              <p class="note">
                百分比是模型的自评置信度（后端 0–1 原值），不是中奖概率。
              </p>
            </div>

            <details
              v-if="detailsOf((row.compound?.details ?? row.prediction?.details))?.length"
              class="details"
            >
              <summary class="caption">后端返回的模型参数</summary>
              <dl class="details__grid">
                <template
                  v-for="entry in detailsOf(row.compound?.details ?? row.prediction?.details)"
                  :key="entry.key"
                >
                  <dt class="caption">{{ entry.key }}</dt>
                  <dd class="num">{{ entry.value }}</dd>
                </template>
              </dl>
            </details>
          </template>

          <StateBlock v-else kind="empty" title="未运行" compact />
        </SurfacePanel>
      </div>
    </section>
  </div>
</template>

<style scoped>
.grid--top {
  align-items: start;
}

.grid--top > * {
  min-width: 0;
}

/* 运行单要 sticky，必须让它的列撑满整行高度；
   否则列被 align-items:start 压成内容高度，sticky 没有可移动的空间。 */
.grid--top > .col-4 {
  align-self: stretch;
}

.params {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s-4);
  align-items: start;
}

.algo-groups {
  display: flex;
  flex-direction: column;
  gap: var(--s-5);
}

.algo-group__hint {
  font-weight: 400;
  color: var(--text-4);
  margin-left: var(--s-2);
}

.algo-group__title {
  display: flex;
  align-items: baseline;
  gap: var(--s-2);
  margin: 0 0 var(--s-2);
  font-size: var(--fs-12);
  font-weight: 500;
  color: var(--text-3);
  letter-spacing: 0.04em;
}

.algo {
  display: grid;
  grid-template-columns: 24px minmax(0, 1fr) auto 92px;
  gap: var(--s-3);
  align-items: center;
  padding: var(--s-2) var(--s-2);
  border-bottom: 1px solid var(--rule-hair);
  cursor: pointer;
  transition: background-color var(--dur-1) var(--ease);
}

.algo:hover {
  background: var(--paper-2);
}

.algo[data-on='true'] {
  background: var(--ink-blue-soft);
}

.algo__check input {
  width: 15px;
  height: 15px;
  accent-color: var(--ink-blue);
  cursor: pointer;
}

.algo__body {
  min-width: 0;
}

.algo__name {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  font-size: var(--fs-13);
  font-weight: 500;
  flex-wrap: wrap;
}

.algo__id {
  font-size: var(--fs-11);
  color: var(--text-4);
}

.algo__desc {
  margin: 2px 0 0;
  font-size: var(--fs-12);
  color: var(--text-3);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.algo__meta {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  white-space: nowrap;
}

.algo__state {
  text-align: right;
  font-size: var(--fs-12);
  color: var(--text-3);
  white-space: nowrap;
}

.is-done {
  color: var(--green);
}

.is-fail {
  color: var(--stamp);
}

.results {
  margin-top: var(--s-6);
  padding-top: var(--s-4);
  border-top: 1px solid var(--rule);
}

.results__title {
  display: flex;
  align-items: center;
  gap: var(--s-3);
  font-size: var(--fs-16);
  margin-bottom: var(--s-3);
}

.tickets {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
  gap: var(--s-4);
  align-items: start;
}

.ticket {
  display: flex;
  flex-direction: column;
  gap: var(--s-3);
}

.ticket__line {
  display: flex;
  align-items: center;
  gap: var(--s-3);
}

.ticket__group {
  display: flex;
  align-items: center;
  gap: var(--s-3);
}

.compound-bill {
  grid-column: 1 / -1;
  margin: 0;
  padding-top: var(--s-2);
  border-top: 1px solid var(--rule-hair);
  font-size: var(--fs-12);
  color: var(--text-2);
}

.compound-bill strong {
  font-weight: 600;
  color: var(--text-1);
}

.compound-note {
  grid-column: 1 / -1;
  margin: 0;
}

.ticket__index {
  font-size: var(--fs-11);
  color: var(--text-4);
  width: 26px;
  text-align: right;
  padding-right: 8px;
  border-right: 1px solid var(--rule-hair);
  align-self: stretch;
  display: flex;
  align-items: center;
  justify-content: flex-end;
}

.ticket__index::before {
  content: '#';
  margin-right: 1px;
  opacity: 0.55;
}

.balls {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.ticket__plus {
  color: var(--text-4);
  padding: 0 2px;
}

.ticket__foot {
  display: flex;
  align-items: center;
  gap: var(--s-3);
  flex-wrap: wrap;
  padding-top: var(--s-2);
  border-top: 1px solid var(--rule-hair);
}

.details {
  margin-top: var(--s-2);
}

.details summary {
  cursor: pointer;
  color: var(--text-3);
}

.details__grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 4px var(--s-4);
  margin: var(--s-2) 0 0;
}

.details__grid dt {
  color: var(--text-3);
}

.details__grid dd {
  margin: 0;
  text-align: right;
  font-size: var(--fs-12);
}

.run-sheet {
  position: sticky;
  top: calc(56px + var(--s-4));
}

.run-metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s-3);
}

.progress {
  height: 6px;
  background: var(--sunken);
  border: 1px solid var(--rule-hair);
  margin-top: var(--s-3);
}

.progress__bar {
  height: 100%;
  background: var(--ink-blue);
  transition: width var(--dur-2) var(--ease);
}

.progress__meta {
  display: flex;
  justify-content: space-between;
  margin-top: var(--s-1);
  font-size: var(--fs-12);
  color: var(--text-3);
}

.run-facts {
  list-style: none;
  margin: var(--s-4) 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.run-facts li {
  display: flex;
  justify-content: space-between;
  gap: var(--s-3);
  font-size: var(--fs-13);
}

.receipt {
  margin-top: var(--s-4);
}

.notes {
  margin: 0;
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
  font-size: var(--fs-12);
  color: var(--text-3);
}

@media (max-width: 1280px) {
  .params {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  /* 窄屏不再并排：算法与运行单各占整行，避免右半边剩下一条空白 */
  .grid--top > .col-8,
  .grid--top > .col-4 {
    grid-column: span 12;
  }

  .run-sheet {
    position: static;
  }

  .run-metrics {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }

  .tickets {
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  }
}

@media (max-width: 760px) {
  .params {
    grid-template-columns: 1fr;
  }

  .tickets {
    grid-template-columns: 1fr;
  }

  .algo {
    grid-template-columns: 24px minmax(0, 1fr);
  }

  .algo__meta,
  .algo__state {
    grid-column: 2;
    text-align: left;
  }
}
</style>