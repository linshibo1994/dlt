<script setup lang="ts">
import { computed } from 'vue'

type Kind = 'live' | 'cached' | 'derived' | 'manual' | 'missing'

const props = withDefaults(
  defineProps<{
    kind?: Kind
    text?: string
    at?: string | number | null
  }>(),
  { kind: 'live' }
)

const labels: Record<Kind, string> = {
  live: '实时接口',
  cached: '缓存结果',
  derived: '本地推算',
  manual: '手动输入',
  missing: '暂无来源'
}

const label = computed(() => props.text || labels[props.kind])
</script>

<template>
  <span class="source" :class="`source--${kind}`" :title="`${label}${at ? ' · ' + at : ''}`">
    <span class="dot" aria-hidden="true" />
    <span class="source__text">{{ label }}</span>
    <span v-if="at" class="source__at num">{{ at }}</span>
  </span>
</template>

<style scoped>
.source {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: var(--fs-11);
  color: var(--text-3);
  white-space: nowrap;
}
.source__at {
  color: var(--text-4);
}
.source--live .dot {
  background: var(--green);
}
.source--cached .dot {
  background: var(--ochre);
}
.source--derived .dot {
  background: var(--ink-blue);
}
.source--manual .dot {
  background: var(--text-3);
}
.source--missing {
  color: var(--err);
}
.source--missing .dot {
  background: var(--err);
}
</style>