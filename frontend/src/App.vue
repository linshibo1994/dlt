<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import {
  NConfigProvider,
  NDialogProvider,
  NMessageProvider,
  darkTheme
} from 'naive-ui'
import AppShell from '@/components/layout/AppShell.vue'
import CommandPalette from '@/components/layout/CommandPalette.vue'
import { useUiStore } from '@/stores/ui'
import { useSystemStore } from '@/stores/system'
import { overridesFor } from '@/styles/naive-theme'

const ui = useUiStore()
const system = useSystemStore()
const router = useRouter()

const theme = computed(() => (ui.resolved === 'dark' ? darkTheme : null))
const overrides = computed(() => overridesFor(ui.resolved))

function onKeydown(event: KeyboardEvent) {
  const meta = event.metaKey || event.ctrlKey
  if (meta && event.key.toLowerCase() === 'k') {
    event.preventDefault()
    ui.paletteOpen = !ui.paletteOpen
    return
  }
  if (meta && event.key === ',') {
    event.preventDefault()
    router.push('/settings')
    return
  }
  if (event.key === 'Escape' && ui.paletteOpen) {
    ui.paletteOpen = false
  }
}

onMounted(() => {
  ui.initSystemListener()
  system.start()
  window.addEventListener('keydown', onKeydown)
})

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeydown)
  system.stop()
})
</script>

<template>
  <NConfigProvider :theme="theme" :theme-overrides="overrides" :abstract="false">
    <NMessageProvider placement="bottom-right" :max="3">
      <NDialogProvider>
        <AppShell>
          <RouterView v-slot="{ Component, route }">
            <component :is="Component" :key="route.path" />
          </RouterView>
        </AppShell>
        <CommandPalette />
      </NDialogProvider>
    </NMessageProvider>
  </NConfigProvider>
</template>