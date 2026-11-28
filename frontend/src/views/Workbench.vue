<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { useMessage } from 'naive-ui'
import {
  AppButton,
  MetricBlock,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall
} from '@/components/ui'
import { useDataStore } from '@/stores/data'
import { usePredictStore } from '@/stores/predict'
import { useSettingsStore } from '@/stores/settings'
import { readEvalSnapshot } from '@/lib/evalCache'
import {
  daysBetween,
  formatDate,
  formatDuration,
  formatInt,
  formatRate,
  relativeTime
} from '@/lib/format'

const router = useRouter()
const message = useMessage()
const data = useDataStore()
const predict = usePredictStore()
const settings = useSettingsStore()

const snapshot = ref(readEvalSnapshot())

/** 数据新鲜度：距离最新开奖已过多少天（>3 天提示该更新了） */
const staleDays = computed(() => {
  const date = data.latest?.date
  if (!date) return null
  return daysBetween(date)
})

const updateLabel = computed(() => (data.updating ? '正在抓取…' : '更新开奖数据'))

async function handleUpdate() {
  const result = await data.update()
  if (!result) {
    message.error(data.updateError ?? '更新失败')
    return
  }
  if (result.skipped) {
    message.info(result.message ?? '已是最新，无需更新')
  } else {
    message.success(
      `更新 ${result.updated_count} 期 · 当前共 ${formatInt(result.total_periods)} 期`
    )
  }
  snapshot.value = readEvalSnapshot()
}

const lastEval = computed(() => {
  const saved = snapshot.value
  if (!saved) return null
  const ranked = [...saved.summary.methods]
    .filter(item => item.ok && item.tested > 0)
    .sort((a, b) => b.front_ge3_rate - a.front_ge3_rate)
  return {
    at: saved.savedAt,
    issues: saved.summary.issues,
    baseline: saved.summary.baseline,
    best: ranked[0] ?? null
  }
})

const recentRuns = computed(() => predict.recent)

onMounted(async () => {
  await Promise.allSettled([data.refreshAll(), predict.loadRecent(6), predict.loadAlgorithms()])
  if (settings.state.autoUpdate) {
    const days = daysBetween(data.latest?.date)
    if (days !== null && days >= 1) {
      await handleUpdate()
    }
  }
})

function openRun(id: string) {
  router.push(`/run/${id}`)
}
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">工作台</h2>
        <p class="page-sub">
          先确认数据新不新鲜，再一次出号；每个数字都标着它是从哪来的。
        </p>
      </div>
      <div class="page-actions">
        <AppButton :loading="data.updating" @click="handleUpdate">{{ updateLabel }}</AppButton>
        <AppButton variant="primary" to="/predict">开始预测</AppButton>
      </div>
    </header>

    <div class="grid">
      <!-- 最新一期 -->
      <SurfacePanel
        class="col-7"
        tone="paper"
        framed
        title="最新一期"
        :meta="data.latestLabel ?? '尚未读取'"
      >
        <template #actions>
          <SourceTag :kind="data.latestError ? 'missing' : 'live'" />
        </template>

        <StateBlock
          v-if="data.loadingLatest && !data.latest"
          kind="loading"
          title="正在读取开奖数据"
          compact
        />
        <StateBlock
          v-else-if="data.latestError && !data.latest"
          kind="error"
          title="读不到开奖数据"
          :detail="data.latestError"
          compact
        >
          <AppButton size="sm" @click="data.loadLatest(true)">重试</AppButton>
        </StateBlock>
        <template v-else-if="data.latest">
          <div class="draw">
            <div class="draw__issue">
              <span class="label">期号</span>
              <strong class="num draw__num">{{ data.latest.issue }}</strong>
            </div>
            <div class="draw__balls">
              <span class="label">前区</span>
              <div class="balls">
                <TicketBall
                  v-for="n in data.latest.front_balls"
                  :key="`f-${n}`"
                  :n="n"
                  area="front"
                  size="md"
                />
              </div>
              <span class="label">后区</span>
              <div class="balls">
                <TicketBall
                  v-for="n in data.latest.back_balls"
                  :key="`b-${n}`"
                  :n="n"
                  area="back"
                  size="md"
                />
              </div>
            </div>
          </div>

          <div class="draw__foot">
            <span class="caption num">{{ formatDate(data.latest.date) }}</span>
            <span v-if="data.latest.sales" class="caption num">
              本期销售 {{ formatInt(data.latest.sales) }} 元
            </span>
            <span v-if="data.latest.pool_money" class="caption num">
              奖池 {{ formatInt(data.latest.pool_money) }} 元
            </span>
            <span
              v-if="staleDays !== null && staleDays >= 3"
              class="chip chip--warn"
            >
              数据已 {{ staleDays }} 天未更新
            </span>
          </div>
        </template>
      </SurfacePanel>

      <!-- 数据台账 -->
      <SurfacePanel class="col-5" tone="stub" title="数据台账" meta="后端 /api/data/stats">
        <template #actions>
          <SourceTag kind="live" :at="data.loadedAt ? relativeTime(data.loadedAt) : undefined" />
        </template>

        <div class="metrics">
          <MetricBlock
            label="历史期数"
            :value="data.totalPeriods !== null ? formatInt(data.totalPeriods) : '—'"
            unit="期"
            size="lg"
          />
          <MetricBlock
            label="起始"
            :value="data.dateRange ? formatDate(data.dateRange.start) : '—'"
            size="md"
          />
          <MetricBlock
            label="截至"
            :value="data.dateRange ? formatDate(data.dateRange.end) : '—'"
            size="md"
          />
        </div>

        <div class="rule rule--dash" />

        <p class="note">
          期数、区间直接来自后端统计接口，不做任何本地估算；抓不到就显示 <span class="num">—</span>。
        </p>

        <template #footer>
          <AppButton
            size="sm"
            variant="quiet"
            :loading="data.loadingStats"
            @click="data.loadStats(true)"
          >
            重新读取
          </AppButton>
          <AppButton size="sm" variant="ghost" to="/data">查看全部记录</AppButton>
        </template>
      </SurfacePanel>
    </div>

    <div class="grid">
      <!-- 最近运行 -->
      <SurfacePanel
        class="col-7"
        title="最近运行"
        meta="每次运行都会落盘成一个存证"
      >
        <template #actions>
          <AppButton size="sm" variant="quiet" to="/predict">新的一次</AppButton>
        </template>

        <StateBlock
          v-if="!recentRuns.length"
          kind="empty"
          title="还没有运行记录"
          detail="选好算法跑一次，结果会自动生成带指纹的存证，可在这里回看。"
          compact
        >
          <AppButton size="sm" variant="primary" to="/predict">去预测</AppButton>
        </StateBlock>

        <ul v-else class="runs">
          <li v-for="run in recentRuns" :key="run.run_id" class="runs__row row-in">
            <button class="runs__main" type="button" @click="openRun(run.run_id)">
              <span class="runs__time num">{{ relativeTime(run.created_at) }}</span>
              <span class="runs__methods">
                <span v-for="m in run.methods.slice(0, 4)" :key="m" class="chip chip--mono">
                  {{ m }}
                </span>
                <span v-if="run.methods.length > 4" class="caption">
                  +{{ run.methods.length - 4 }}
                </span>
              </span>
              <span class="runs__stat num">
                {{ run.ok_count }}/{{ run.total }} 成功 ·
                {{ formatDuration(run.total_elapsed_ms) }}
              </span>
            </button>
            <span class="runs__finger num" :title="run.fingerprint">
              {{ run.fingerprint.slice(0, 8) }}
            </span>
          </li>
        </ul>
      </SurfacePanel>

      <!-- 上次验证 -->
      <SurfacePanel class="col-5" tone="stub" title="上次验证" meta="真实滚动回测的结果快照">
        <template #actions>
          <SourceTag v-if="lastEval" kind="cached" :at="relativeTime(lastEval.at)" />
        </template>

        <StateBlock
          v-if="!lastEval"
          kind="empty"
          title="还没跑过回测"
          detail="验证会用真实开奖逐期核对算法，并给出随机基线作为参照。"
          compact
        >
          <AppButton size="sm" variant="primary" to="/verify">去验证一次</AppButton>
        </StateBlock>

        <template v-else>
          <div class="eval">
            <div class="eval__row">
              <span class="label">窗口</span>
              <span class="num">最近 {{ lastEval.issues }} 期</span>
            </div>
            <div class="eval__row">
              <span class="label">随机基线 · 前区命中≥3</span>
              <span class="num strong">{{ formatRate(lastEval.baseline.front_ge3_rate) }}</span>
            </div>
            <div v-if="lastEval.best" class="eval__best">
              <div class="eval__row">
                <span class="label">表现最好的算法</span>
                <span class="strong">{{ lastEval.best.name || lastEval.best.method }}</span>
              </div>
              <div class="eval__row">
                <span class="label">它的前区命中≥3</span>
                <span class="num strong stamp-text">
                  {{ formatRate(lastEval.best.front_ge3_rate) }}
                </span>
              </div>
              <div class="eval__row">
                <span class="label">相对随机</span>
                <span class="num">
                  {{
                    lastEval.baseline.front_ge3_rate > 0
                      ? `${(lastEval.best.front_ge3_rate / lastEval.baseline.front_ge3_rate).toFixed(2)}×`
                      : '—'
                  }}
                </span>
              </div>
            </div>
            <p class="note">
              这是上次验证时的快照，不是实时值；要最新结果请重新跑一次。
            </p>
          </div>
        </template>
      </SurfacePanel>
    </div>

    <!-- 使用路径 -->
    <SurfacePanel tone="flush" class="steps">
      <ol class="steps__list">
        <li>
          <span class="steps__index num">01</span>
          <div>
            <h3 class="steps__title">选算法出号</h3>
            <p class="note">默认已选三个推荐算法，一次点击就能出号；每行的耗时都是真实测量。</p>
          </div>
        </li>
        <li>
          <span class="steps__index num">02</span>
          <div>
            <h3 class="steps__title">用开奖核对</h3>
            <p class="note">跑一次滚动回测，看命中率是否真的高过随机基线。</p>
          </div>
        </li>
        <li>
          <span class="steps__index num">03</span>
          <div>
            <h3 class="steps__title">留下存证</h3>
            <p class="note">每次运行都有 <span class="mono">run_id</span> 与指纹，事后可复核，不能事后美化。</p>
          </div>
        </li>
      </ol>
    </SurfacePanel>
  </div>
</template>

<style scoped>
.draw {
  display: flex;
  gap: var(--s-6);
  align-items: flex-start;
  flex-wrap: wrap;
}

.draw__issue {
  display: flex;
  flex-direction: column;
  gap: var(--s-1);
  padding-right: var(--s-5);
  border-right: 1px solid var(--rule-hair);
}

.draw__num {
  font-size: var(--fs-28);
  line-height: 1.1;
  letter-spacing: 0.02em;
}

.draw__balls {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.balls {
  display: flex;
  gap: var(--s-2);
  flex-wrap: wrap;
}

.draw__foot {
  display: flex;
  gap: var(--s-4);
  align-items: center;
  flex-wrap: wrap;
  margin-top: var(--s-5);
  padding-top: var(--s-3);
  border-top: 1px solid var(--rule-hair);
}

.metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s-4);
}

.runs {
  list-style: none;
  margin: 0;
  padding: 0;
}

.runs__row {
  display: flex;
  align-items: center;
  gap: var(--s-3);
  border-bottom: 1px solid var(--rule-hair);
}

.runs__row:last-child {
  border-bottom: 0;
}

.runs__main {
  flex: 1;
  min-width: 0;
  display: grid;
  grid-template-columns: 92px minmax(0, 1fr) auto;
  align-items: center;
  gap: var(--s-3);
  padding: var(--s-3) 0;
  background: none;
  border: 0;
  text-align: left;
  cursor: pointer;
  color: inherit;
  font: inherit;
}

.runs__main:hover .runs__time {
  color: var(--stamp);
}

.runs__time {
  font-size: var(--fs-12);
  color: var(--text-3);
  transition: color var(--dur-1) var(--ease);
}

.runs__methods {
  display: flex;
  gap: var(--s-1);
  flex-wrap: wrap;
  min-width: 0;
}

.runs__stat {
  font-size: var(--fs-12);
  color: var(--text-2);
  white-space: nowrap;
}

.runs__finger {
  font-size: var(--fs-11);
  color: var(--text-4);
}

.eval {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.eval__row {
  display: flex;
  justify-content: space-between;
  gap: var(--s-3);
  align-items: baseline;
}

.eval__best {
  margin-top: var(--s-2);
  padding-top: var(--s-3);
  border-top: 1px dashed var(--rule);
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.stamp-text {
  color: var(--stamp);
}

.steps {
  margin-top: var(--s-6);
}

.steps__list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s-6);
}

.steps__list li {
  display: flex;
  gap: var(--s-3);
  align-items: flex-start;
}

.steps__index {
  font-size: var(--fs-20);
  color: var(--rule);
  line-height: 1;
}

.steps__title {
  margin: 0 0 var(--s-1);
  font-size: var(--fs-14);
  font-weight: 600;
}

@media (max-width: 1180px) {
  .metrics {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 760px) {
  .steps__list {
    grid-template-columns: 1fr;
    gap: var(--s-4);
  }

  .runs__main {
    grid-template-columns: 1fr;
    gap: var(--s-1);
  }
}
</style>