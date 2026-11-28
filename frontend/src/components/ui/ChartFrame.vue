<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { echarts, type EChartsCoreOption } from '@/lib/echarts'
import { useUiStore } from '@/stores/ui'
import StateBlock from './StateBlock.vue'

const props = withDefaults(
  defineProps<{
    option?: EChartsCoreOption | null
    height?: number | string
    loading?: boolean
    error?: string | null
    empty?: boolean
    emptyText?: string
    ariaLabel?: string
  }>(),
  { height: 280, emptyText: '没有可画的数据' }
)

const ui = useUiStore()
const el = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null
let observer: ResizeObserver | null = null

const boxStyle = computed(() => ({
  height:
    typeof props.height === 'number' ? `${props.height}px` : props.height
}))

const showChart = computed(
  () => !props.loading && !props.error && !props.empty && !!props.option
)

function render() {
  const node = el.value
  if (!node || !props.option) return
  if (!chart) {
    chart = echarts.init(node, undefined, { renderer: 'canvas' })
  }
  chart.setOption(props.option, true)
}

function resize() {
  chart?.resize()
}

onMounted(() => {
  if (el.value) {
    observer = new ResizeObserver(() => resize())
    observer.observe(el.value)
  }
  render()
})

watch(
  () => props.option,
  async (value) => {
    if (!value) {
      chart?.clear()
      return
    }
    await nextTick()
    render()
  },
  { deep: true }
)

// 主题切换：CSS 变量变了，ECharts 不会自动重画，必须销毁重建
watch(
  () => ui.resolved,
  async () => {
    await nextTick()
    chart?.dispose()
    chart = null
    render()
    resize()
  }
)

onBeforeUnmount(() => {
  observer?.disconnect()
  observer = null
  chart?.dispose()
  chart = null
})

defineExpose({ chart, resize })
</script>

<template>
  <div class="chart" :style="boxStyle" :aria-label="ariaLabel" role="img">
    <div v-show="showChart" ref="el" class="chart__canvas" />

    <StateBlock
      v-if="loading"
      kind="loading"
      title="正在计算"
      detail="图表只在拿到真实结果后绘制"
      compact
      class="chart__state"
    />
    <StateBlock
      v-else-if="error"
      kind="error"
      title="图表没有数据"
      :detail="error"
      compact
      class="chart__state"
    />
    <StateBlock
      v-else-if="empty || !option"
      kind="empty"
      :title="emptyText"
      compact
      class="chart__state"
    />
  </div>
</template>

<style scoped>
.chart {
  position: relative;
  width: 100%;
  min-width: 0;
}
.chart__canvas {
  position: absolute;
  inset: 0;
}
.chart__state {
  position: absolute;
  inset: 0;
  justify-content: center;
  background: var(--paper);
  border-style: dashed;
}
</style>