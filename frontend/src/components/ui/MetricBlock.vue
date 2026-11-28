<script setup lang="ts">
withDefaults(
  defineProps<{
    label: string
    value: string | number | null | undefined
    unit?: string
    hint?: string
    size?: 'md' | 'lg'
    tone?: 'default' | 'stamp' | 'muted'
  }>(),
  { size: 'md', tone: 'default' }
)
</script>

<template>
  <div class="metric" :class="[`metric--${size}`, `metric--${tone}`]">
    <div class="metric__label label">{{ label }}</div>
    <div class="metric__line">
      <span class="metric__value num">{{
        value === null || value === undefined || value === '' ? '—' : value
      }}</span>
      <span v-if="unit && value !== null && value !== undefined" class="metric__unit">{{
        unit
      }}</span>
    </div>
    <div v-if="hint || $slots.hint" class="metric__hint">
      <slot name="hint">{{ hint }}</slot>
    </div>
  </div>
</template>

<style scoped>
.metric {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.metric__label {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.metric__line {
  display: flex;
  align-items: baseline;
  gap: 4px;
  min-width: 0;
}
.metric__value {
  font-size: var(--fs-28);
  font-weight: 600;
  line-height: 1.05;
  letter-spacing: -0.01em;
}
.metric--lg .metric__value {
  font-size: var(--fs-40);
}
.metric--stamp .metric__value {
  color: var(--stamp);
}
.metric--muted .metric__value {
  color: var(--text-3);
}
.metric__unit {
  font-family: var(--font-num);
  font-size: var(--fs-12);
  color: var(--text-3);
}
.metric__hint {
  font-size: var(--fs-11);
  line-height: 1.4;
  color: var(--text-3);
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
</style>