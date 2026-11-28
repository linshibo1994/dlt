<script setup lang="ts">
/**
 * 手绘的一套字形：24 格、1.5px 描边、方头方角。
 * 不用图标库——圆形端点 + 统一曲线是"模板感"的重要来源。
 */
import type { IconName } from './types'

withDefaults(
  defineProps<{
    name: IconName
    size?: number
    title?: string
  }>(),
  { size: 16, title: undefined }
)
</script>

<template>
  <svg
    class="app-icon"
    :width="size"
    :height="size"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    stroke-width="1.5"
    stroke-linecap="square"
    stroke-linejoin="miter"
    aria-hidden="true"
    focusable="false"
  >
    <title v-if="title">{{ title }}</title>

    <template v-if="name === 'workbench'">
      <rect x="3.5" y="6.5" width="17" height="11" />
      <path d="M3.5 10.5h17M7 14h4M13.5 14h3.5" />
    </template>

    <template v-else-if="name === 'predict'">
      <circle cx="8.5" cy="13" r="3.5" />
      <circle cx="15.5" cy="13" r="3.5" />
      <circle cx="12" cy="6.5" r="2.5" />
    </template>

    <template v-else-if="name === 'verify'">
      <rect x="4" y="4" width="16" height="16" />
      <path d="M8.5 12.4l2.4 2.4 4.6-5.2" />
    </template>

    <template v-else-if="name === 'data'">
      <rect x="3.5" y="4.5" width="17" height="15" />
      <path d="M3.5 9.5h17M9.5 9.5v10M15 9.5v10" />
    </template>

    <template v-else-if="name === 'lab'">
      <path d="M9.5 3.5h5M11.2 3.5v5.1L6 18.2a1.6 1.6 0 001.4 2.3h9.2a1.6 1.6 0 001.4-2.3l-5.2-9.6V3.5" />
      <path d="M8.4 14.5h7.2" />
    </template>

    <template v-else-if="name === 'settings'">
      <path d="M3.5 8h17M3.5 16h17" />
      <rect x="6.5" y="5.2" width="3" height="5.6" fill="currentColor" stroke="none" />
      <rect x="14.5" y="13.2" width="3" height="5.6" fill="currentColor" stroke="none" />
    </template>

    <template v-else-if="name === 'search'">
      <circle cx="10.8" cy="10.8" r="5.8" />
      <path d="M15.1 15.1l4.6 4.6" />
    </template>

    <template v-else-if="name === 'menu'">
      <path d="M4 7.5h16M4 12h16M4 16.5h16" />
    </template>

    <template v-else-if="name === 'refresh'">
      <path d="M20 12a8 8 0 11-2.4-5.7" />
      <path d="M20.2 4.2v4.2h-4.2" />
    </template>

    <template v-else-if="name === 'sun'">
      <circle cx="12" cy="12" r="4.2" />
      <path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M18.4 5.6L17 7M7 17l-1.4 1.4" />
    </template>

    <template v-else-if="name === 'moon'">
      <path d="M20 13.4A8.2 8.2 0 019.8 4 8.6 8.6 0 1020 13.4z" />
    </template>

    <template v-else-if="name === 'auto'">
      <rect x="3.5" y="4.5" width="17" height="15" />
      <path d="M3.5 12h17" />
      <path d="M12 4.5v15" stroke-dasharray="2 2" />
      <path d="M6.5 17.5V12M17.5 6.5V12" stroke="none" />
    </template>
  </svg>
</template>

<style scoped>
.app-icon {
  display: inline-block;
  flex: none;
  vertical-align: -0.15em;
}
</style>