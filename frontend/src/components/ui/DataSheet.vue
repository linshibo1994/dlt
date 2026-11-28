<script setup lang="ts">
import { NDataTable } from 'naive-ui'
import type { DataTableColumns } from 'naive-ui'

withDefaults(
  defineProps<{
    columns: DataTableColumns<any>
    data: any[]
    loading?: boolean
    rowKey?: (row: any) => string | number
    pageSize?: number
    paginate?: boolean
    maxHeight?: number
    emptyText?: string
    size?: 'small' | 'medium'
  }>(),
  { paginate: false, pageSize: 20, size: 'small' }
)
</script>

<template>
  <NDataTable
    :columns="columns"
    :data="data"
    :loading="loading"
    :row-key="rowKey"
    :max-height="maxHeight"
    :pagination="
      paginate
        ? { pageSize, showSizePicker: false, prefix: ({ itemCount }) => `共 ${itemCount} 条` }
        : false
    "
    :size="size"
    :bordered="false"
    :single-line="false"
    :striped="false"
  >
    <template #empty>
      <div class="sheet-empty">{{ emptyText || '没有记录' }}</div>
    </template>
  </NDataTable>
</template>

<style scoped>
.sheet-empty {
  padding: var(--s-6) 0;
  text-align: center;
  font-size: var(--fs-12);
  color: var(--text-3);
}
</style>