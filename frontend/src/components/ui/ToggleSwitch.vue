<script setup lang="ts">
const props = withDefaults(
  defineProps<{
    modelValue: boolean
    label: string
    disabled?: boolean
    /** 关闭时右侧显示的说明 */
    hint?: string
  }>(),
  {}
)

const emit = defineEmits<{ 'update:modelValue': [value: boolean] }>()

function toggle() {
  if (props.disabled) return
  emit('update:modelValue', !props.modelValue)
}

function onKey(event: KeyboardEvent) {
  if (event.key === ' ' || event.key === 'Enter') {
    event.preventDefault()
    toggle()
  }
}
</script>

<template>
  <span class="toggle">
    <button
      type="button"
      class="switch"
      role="switch"
      :aria-checked="modelValue"
      :aria-label="label"
      :disabled="disabled"
      :tabindex="0"
      @click="toggle"
      @keydown="onKey"
    />
    <span class="toggle__text">
      <span class="toggle__label">{{ label }}</span>
      <span v-if="hint" class="toggle__hint">{{ hint }}</span>
    </span>
  </span>
</template>

<style scoped>
.toggle {
  display: flex;
  align-items: flex-start;
  gap: var(--s-3);
}
.toggle__text {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}
.toggle__label {
  font-size: var(--fs-13);
  color: var(--text-1);
  line-height: 1.4;
}
.toggle__hint {
  font-size: var(--fs-11);
  color: var(--text-3);
  line-height: 1.45;
}
.switch {
  margin-top: 1px;
}
</style>