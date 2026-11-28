<script setup lang="ts">
import { computed, useAttrs } from 'vue'
import type { SegOption } from './types'

const props = withDefaults(
  defineProps<{
    options: SegOption[]
    modelValue: string
    ariaLabel?: string
    size?: 'sm' | 'md'
    block?: boolean
  }>(),
  { size: 'md' }
)

const emit = defineEmits<{ 'update:modelValue': [value: string] }>()

const attrs = useAttrs()
const groupLabel = computed(
  () => props.ariaLabel ?? (attrs['aria-label'] as string | undefined) ?? ''
)

const index = computed(() =>
  props.options.findIndex((item) => item.value === props.modelValue)
)

function pick(value: string) {
  if (value !== props.modelValue) emit('update:modelValue', value)
}

function onKey(event: KeyboardEvent) {
  const { key } = event
  if (key !== 'ArrowLeft' && key !== 'ArrowRight') return
  event.preventDefault()
  const step = key === 'ArrowRight' ? 1 : -1
  const next = (index.value + step + props.options.length) % props.options.length
  const target = props.options[next]
  if (target) pick(target.value)
}
</script>

<template>
  <div
    class="seg"
    :class="[size === 'sm' ? 'seg--sm' : '', block ? 'seg--block' : '']"
    role="radiogroup"
    v-bind="attrs"
    :aria-label="groupLabel"
    @keydown="onKey"
  >
    <button
      v-for="opt in options"
      :key="String(opt.value)"
      type="button"
      role="radio"
      class="seg__item"
      :aria-checked="opt.value === modelValue"
      :tabindex="opt.value === modelValue ? 0 : -1"
      :title="opt.hint"
      @click="pick(opt.value)"
    >
      {{ opt.label }}
    </button>
  </div>
</template>

<style scoped>
.seg--block {
  display: flex;
  width: 100%;
}
.seg--block .seg__item {
  flex: 1;
}
.seg--sm .seg__item {
  height: 24px;
  font-size: var(--fs-11);
  padding: 0 8px;
}
</style>