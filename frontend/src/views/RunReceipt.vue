<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useMessage } from 'naive-ui'
import {
  AppButton,
  SourceTag,
  StateBlock,
  SurfacePanel,
  TicketBall
} from '@/components/ui'
import { getRun } from '@/api/predict'
import { formatDateTime, formatDuration, formatRate } from '@/lib/format'
import type { RunRecord } from '@/types'

const route = useRoute()
const router = useRouter()
const message = useMessage()

const runId = computed(() => String(route.params.runId ?? ''))
const record = ref<RunRecord | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)

const params = computed(() => {
  if (!record.value) return []
  return Object.entries(record.value.params ?? {})
    .filter(([, value]) => value !== null && typeof value !== 'object')
    .map(([key, value]) => ({ key, value: String(value) }))
})

const okCount = computed(
  () => record.value?.results.filter(item => item.ok).length ?? 0
)

async function load() {
  if (!runId.value) return
  loading.value = true
  error.value = null
  try {
    record.value = await getRun(runId.value)
  } catch (e) {
    error.value = (e as { message?: string }).message ?? '读取失败'
  } finally {
    loading.value = false
  }
}

async function copy(text: string, label: string) {
  try {
    await navigator.clipboard.writeText(text)
    message.success(`${label}已复制`)
  } catch {
    message.warning('浏览器拒绝了复制，请手动选择文本')
  }
}

function download() {
  if (!record.value) return
  const blob = new Blob([JSON.stringify(record.value, null, 2)], {
    type: 'application/json'
  })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `dlt-run-${record.value.run_id}.json`
  anchor.click()
  URL.revokeObjectURL(url)
}

onMounted(load)
</script>

<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h2 class="page-title">运行存证</h2>
        <p class="page-sub">
          一次运行的完整记录：参数、指纹、每个算法的结果与耗时。存证只读，可以导出复核。
        </p>
      </div>
      <div class="page-actions">
        <AppButton variant="quiet" size="sm" @click="router.push('/predict')">
          再跑一次
        </AppButton>
        <AppButton size="sm" :disabled="!record" @click="download">导出 JSON</AppButton>
      </div>
    </header>

    <StateBlock v-if="loading" kind="loading" title="正在读取存证" />
    <StateBlock v-else-if="error" kind="error" title="读不到这次运行" :detail="error">
      <AppButton size="sm" @click="load">重试</AppButton>
      <AppButton size="sm" variant="quiet" @click="router.push('/')">回工作台</AppButton>
    </StateBlock>

    <template v-else-if="record">
      <SurfacePanel
        title="身份"
        :meta="formatDateTime(record.created_at)"
        tone="stub"
        framed
      >
        <template #actions>
          <SourceTag kind="manual" text="服务端落盘" />
        </template>

        <div class="ident">
          <div class="ident__row">
            <span class="label">run_id</span>
            <code class="mono ident__value">{{ record.run_id }}</code>
            <AppButton size="sm" variant="quiet" @click="copy(record.run_id, 'run_id')">
              复制
            </AppButton>
          </div>
          <div class="ident__row">
            <span class="label">指纹</span>
            <code class="mono ident__value ident__value--wrap">{{ record.fingerprint }}</code>
            <AppButton size="sm" variant="quiet" @click="copy(record.fingerprint, '指纹')">
              复制
            </AppButton>
          </div>
          <div class="ident__row">
            <span class="label">方式</span>
            <span>{{ record.mode === 'compound' ? '复式' : '单式' }}</span>
          </div>
          <div class="ident__row">
            <span class="label">总耗时</span>
            <span class="num">{{ formatDuration(record.total_elapsed_ms) }}</span>
          </div>
          <div class="ident__row">
            <span class="label">成功</span>
            <span class="num">{{ okCount }} / {{ record.results.length }}</span>
          </div>
        </div>

        <div v-if="params.length" class="params">
          <span class="label">参数</span>
          <dl class="params__grid">
            <template v-for="entry in params" :key="entry.key">
              <dt class="caption">{{ entry.key }}</dt>
              <dd class="num">{{ entry.value }}</dd>
            </template>
          </dl>
        </div>
      </SurfacePanel>

      <SurfacePanel class="block-gap" title="结果" :meta="`${record.results.length} 个算法`">
        <div class="receipts">
          <article
            v-for="item in record.results"
            :key="item.method"
            class="receipt"
            :data-ok="item.ok"
          >
            <header class="receipt__head">
              <span class="strong">{{ item.name || item.method }}</span>
              <code class="mono method-id">{{ item.method }}</code>
              <span class="toolbar__spacer" />
              <span class="chip" :class="item.ok ? 'chip--on' : 'chip--stamp'">
                {{ item.ok ? '成功' : '失败' }}
              </span>
              <span class="caption num">{{ formatDuration(item.elapsed_ms) }}</span>
            </header>

            <p v-if="!item.ok" class="error-box">{{ item.error || '后端未给出原因' }}</p>

            <template v-else-if="item.compound">
              <div class="line">
                <span class="label">前区</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in item.compound.front_balls"
                    :key="`cf-${item.method}-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                  />
                </div>
              </div>
              <div class="line">
                <span class="label">后区</span>
                <div class="balls">
                  <TicketBall
                    v-for="n in item.compound.back_balls"
                    :key="`cb-${item.method}-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                  />
                </div>
              </div>
              <div class="line line--foot">
                <span class="caption num">
                  {{ item.compound.total_combinations ?? 0 }} 注 ·
                  {{ item.compound.total_cost ?? 0 }} 元
                </span>
                <span
                  v-if="item.compound.confidence != null"
                  class="chip chip--mono"
                  title="模型自评，不是中奖概率"
                >
                  自评 {{ formatRate(item.compound.confidence, 0) }}
                </span>
              </div>
            </template>

            <template v-else>
              <div
                v-for="(group, index) in item.predictions?.length
                  ? item.predictions
                  : item.prediction
                    ? [item.prediction]
                    : []"
                :key="`${item.method}-${index}`"
                class="line"
              >
                <span class="caption num ticket__index" :aria-label="`第 ${index + 1} 注`">
                  {{ index + 1 }}
                </span>
                <div class="balls">
                  <TicketBall
                    v-for="n in group.front_balls"
                    :key="`f-${item.method}-${index}-${n}`"
                    :n="n"
                    area="front"
                    size="sm"
                  />
                  <span class="plus">+</span>
                  <TicketBall
                    v-for="n in group.back_balls"
                    :key="`b-${item.method}-${index}-${n}`"
                    :n="n"
                    area="back"
                    size="sm"
                  />
                </div>
                <span
                  v-if="group.confidence != null"
                  class="chip chip--mono"
                  title="模型自评，不是中奖概率"
                >
                  {{ formatRate(group.confidence, 0) }}
                </span>
              </div>
            </template>
          </article>
        </div>
      </SurfacePanel>
    </template>

    <StateBlock v-else kind="empty" title="没有这次运行的记录" detail="run_id 可能已经过期或被清理。" />
  </div>
</template>

<style scoped>
.ident {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
}

.ident__row {
  display: flex;
  align-items: center;
  gap: var(--s-3);
  min-width: 0;
}

.ident__value {
  font-size: var(--fs-12);
  color: var(--text-1);
}

.ident__value--wrap {
  overflow-wrap: anywhere;
}

.params {
  margin-top: var(--s-4);
  padding-top: var(--s-3);
  border-top: 1px dashed var(--rule);
}

.params__grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 4px var(--s-4);
  margin: var(--s-2) 0 0;
}

.params__grid dt {
  color: var(--text-3);
}

.params__grid dd {
  margin: 0 0 var(--s-2);
  font-size: var(--fs-12);
}

.block-gap {
  margin-top: var(--s-5);
}

.receipts {
  display: flex;
  flex-direction: column;
  gap: var(--s-4);
}

.receipt {
  border: 1px solid var(--rule-hair);
  padding: var(--s-3);
  background: var(--paper-2);
}

.receipt[data-ok='false'] {
  border-left: 3px solid var(--stamp);
}

.receipt__head {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  margin-bottom: var(--s-2);
  flex-wrap: wrap;
}

.method-id {
  font-size: var(--fs-11);
  color: var(--text-4);
}

.ticket__index {
  width: 26px;
  text-align: right;
  padding-right: 8px;
  border-right: 1px solid var(--rule-hair);
  color: var(--text-4);
}

.ticket__index::before {
  content: '#';
  margin-right: 1px;
  opacity: 0.55;
}

.line {
  display: flex;
  align-items: center;
  gap: var(--s-3);
}

.line--foot {
  margin-top: var(--s-2);
  padding-top: var(--s-2);
  border-top: 1px solid var(--rule-hair);
}

.balls {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}

.plus {
  color: var(--text-4);
}
</style>