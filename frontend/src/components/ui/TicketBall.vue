<script setup lang="ts">
import { computed } from 'vue'

const props = withDefaults(
  defineProps<{
    n: number | string
    area?: 'front' | 'back'
    state?: 'idle' | 'hit' | 'miss' | 'dan' | 'tuo'
    size?: 'sm' | 'md' | 'lg'
    pad?: boolean
    /** 覆盖 aria 文案，例如"前区 07，命中" */
    label?: string
  }>(),
  { area: 'front', state: 'idle', size: 'md', pad: true }
)

const text = computed(() => {
  const raw = String(props.n)
  if (!props.pad) return raw
  return raw.length === 1 ? `0${raw}` : raw
})

const aria = computed(
  () =>
    props.label ??
    `${props.area === 'front' ? '前区' : '后区'} ${text.value}${
      props.state === 'hit' ? '，命中' : ''
    }`
)
</script>

<template>
  <span
    class="ball"
    :class="[`ball--${area}`, `ball--${size}`, `is-${state}`]"
    :role="state === 'hit' ? 'img' : undefined"
    :aria-label="aria"
  >
    <span class="ball__n num">{{ text }}</span>
    <span v-if="state === 'dan'" class="ball__mark">胆</span>
    <span v-else-if="state === 'tuo'" class="ball__mark">拖</span>
  </span>
</template>

<style scoped>
.ball {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border: 1.5px solid var(--ball-front-line);
  border-radius: var(--r-full);
  background: var(--ball-front-bg);
  color: var(--ball-front-fg);
  flex: none;
  transition: border-color var(--dur-2) var(--ease),
    color var(--dur-2) var(--ease), background-color var(--dur-2) var(--ease);
}

.ball--sm {
  width: 24px;
  height: 24px;
  border-width: 1px;
}
.ball--sm .ball__n {
  font-size: var(--fs-11);
}
.ball--lg {
  width: 44px;
  height: 44px;
}
.ball--lg .ball__n {
  font-size: var(--fs-16);
}

.ball__n {
  font-family: var(--font-num);
  font-variant-numeric: tabular-nums lining-nums;
  font-size: var(--fs-13);
  font-weight: 600;
  line-height: 1;
}

/* 后区：靠填充反白，不靠色相 */
.ball--back {
  background: var(--ball-back-bg);
  color: var(--ball-back-fg);
  border-color: var(--ball-back-line);
}

/* 命中：朱红描边 + 朱红数字（不是发光） */
.ball.is-hit {
  border-color: var(--ball-hit-line);
  color: var(--ball-hit-fg);
  box-shadow: inset 0 0 0 1px var(--ball-hit-line);
}
.ball--back.is-hit {
  background: var(--ball-back-bg);
}

/* 未命中：压灰，避免和命中抢注意力 */
.ball.is-miss {
  border-color: var(--ball-miss-line);
  color: var(--ball-miss-fg);
}

.ball.is-dan {
  border-color: var(--ball-dan);
  color: var(--ball-dan);
}
.ball.is-tuo {
  border-color: var(--ball-tuo);
  color: var(--ball-tuo);
}

.ball__mark {
  position: absolute;
  right: -4px;
  bottom: -4px;
  width: 14px;
  height: 14px;
  border-radius: var(--r-full);
  background: currentColor;
  color: var(--paper);
  font-size: 9px;
  line-height: 14px;
  text-align: center;
  font-weight: 600;
}
</style>