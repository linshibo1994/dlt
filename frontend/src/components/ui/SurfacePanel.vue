<script setup lang="ts">
withDefaults(
  defineProps<{
    title?: string
    meta?: string
    tone?: 'paper' | 'stub' | 'inverse' | 'flush'
    framed?: boolean
    flushBody?: boolean
    tightBody?: boolean
    as?: string
  }>(),
  { tone: 'paper', as: 'section' }
)
</script>

<template>
  <component
    :is="as"
    class="surface panel"
    :class="[
      tone === 'stub' ? 'surface--stub' : '',
      tone === 'inverse' ? 'surface--inverse' : '',
      tone === 'flush' ? 'surface--flush' : '',
      framed ? 'surface--framed' : ''
    ]"
  >
    <header v-if="title || $slots.head || $slots.actions" class="surface__head">
      <span v-if="title" class="surface__title">{{ title }}</span>
      <slot name="head" />
      <span v-if="meta" class="surface__meta num">{{ meta }}</span>
      <span v-if="$slots.actions" class="panel__actions">
        <slot name="actions" />
      </span>
    </header>
    <div
      class="surface__body"
      :class="{
        'surface__body--flush': flushBody,
        'surface__body--tight': tightBody
      }"
    >
      <slot />
    </div>
    <footer v-if="$slots.footer" class="panel__foot">
      <slot name="footer" />
    </footer>
  </component>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
}
.panel__actions {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: var(--s-2);
}
.panel__foot {
  padding: var(--s-2) var(--s-4);
  border-top: 1px solid var(--rule-hair);
  font-size: var(--fs-11);
  color: var(--text-3);
}
</style>