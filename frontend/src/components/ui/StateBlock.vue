<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    kind?: 'loading' | 'empty' | 'error' | 'offline'
    title?: string
    detail?: string
    compact?: boolean
  }>(),
  { kind: 'empty' }
)

const defaultTitle = computed(
  () =>
    ({
      loading: '正在读取',
      empty: '这里还没有数据',
      error: '这次没有成功',
      offline: '连不上后端'
    })[props.kind]
)
</script>

<template>
  <div
    class="state"
    :class="[`state--${kind}`, compact ? 'state--compact' : '']"
    :role="kind === 'error' || kind === 'offline' ? 'alert' : 'status'"
  >
    <div class="state__head">
      <span v-if="kind === 'loading'" class="spin" aria-hidden="true" />
      <span class="state__title">{{ title || defaultTitle }}</span>
    </div>
    <p v-if="detail" class="state__detail">{{ detail }}</p>
    <div v-if="$slots.default" class="state__actions">
      <slot />
    </div>
  </div>
</template>

<style scoped>
.state {
  display: flex;
  flex-direction: column;
  gap: var(--s-2);
  padding: var(--s-5);
  border: 1px dashed var(--rule);
  border-radius: var(--r-1);
  background: var(--paper);
  min-width: 0;
}
.state--compact {
  padding: var(--s-3);
  gap: var(--s-1);
}
.state__head {
  display: flex;
  align-items: center;
  gap: var(--s-2);
  color: var(--text-2);
}
.state__title {
  font-size: var(--fs-13);
  font-weight: 600;
}
.state__detail {
  font-size: var(--fs-12);
  line-height: var(--lh-body);
  color: var(--text-3);
  max-width: 64ch;
}
.state__actions {
  display: flex;
  gap: var(--s-2);
  flex-wrap: wrap;
  margin-top: var(--s-1);
}
.state--error,
.state--offline {
  border: 1.5px solid var(--err);
  background-image: var(--hatch);
}
.state--error .state__title,
.state--offline .state__title {
  color: var(--err);
}
</style>