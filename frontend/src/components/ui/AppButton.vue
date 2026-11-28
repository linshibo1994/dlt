<script setup lang="ts">
import { RouterLink } from 'vue-router'

type Variant = 'default' | 'primary' | 'stamp' | 'ghost' | 'quiet' | 'danger'
type Size = 'sm' | 'md' | 'lg'

withDefaults(
  defineProps<{
    variant?: Variant
    size?: Size
    block?: boolean
    loading?: boolean
    disabled?: boolean
    to?: string
    type?: 'button' | 'submit' | 'reset'
    title?: string
  }>(),
  { variant: 'default', size: 'md', type: 'button' }
)
</script>

<template>
  <component
    :is="to ? RouterLink : 'button'"
    :to="to"
    :type="to ? undefined : type"
    :disabled="to ? undefined : disabled || loading"
    :aria-disabled="disabled || loading ? 'true' : undefined"
    :aria-busy="loading ? 'true' : undefined"
    :title="title"
    class="btn"
    :class="[
      `btn--${variant}`,
      size !== 'md' ? `btn--${size}` : '',
      block ? 'btn--block' : ''
    ]"
  >
    <span v-if="loading" class="spin" aria-hidden="true" />
    <span v-else-if="$slots.icon" class="btn__icon" aria-hidden="true">
      <slot name="icon" />
    </span>
    <slot />
  </component>
</template>