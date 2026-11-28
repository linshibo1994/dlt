<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { AppIcon } from '@/components/ui'
import type { IconName } from '@/components/ui/types'
import { useUiStore } from '@/stores/ui'
import { useSystemStore } from '@/stores/system'
import { primaryNav, secondaryNav } from '@/config/nav'

const ui = useUiStore()
const system = useSystemStore()
const route = useRoute()

const navOpen = ref(false)

const iconMap: Record<string, IconName> = {
  '/': 'workbench',
  '/predict': 'predict',
  '/verify': 'verify',
  '/data': 'data',
  '/lab': 'lab',
  '/settings': 'settings'
}

const iconFor = (to: string): IconName => iconMap[to] ?? 'workbench'

const pageTitle = computed(() => (route.meta.title as string) || '工作台')

const healthClass = computed(() => {
  if (system.online === true) return 'is-ok'
  if (system.online === false) return 'is-down'
  return 'is-idle'
})

const healthLabel = computed(() => {
  if (system.online === false) return '后端未连接'
  if (system.online === null) return '正在探测'
  return system.latencyMs !== null ? `已连接 · ${system.latencyMs}ms` : '已连接'
})

const periods = computed(() =>
  typeof system.info?.total_periods === 'number'
    ? system.info.total_periods.toLocaleString('zh-CN')
    : null
)

const version = computed(() => system.info?.api_version ?? null)

const themeIcon = computed<IconName>(() => {
  if (ui.themeMode === 'dark') return 'moon'
  if (ui.themeMode === 'auto') return 'auto'
  return 'sun'
})

const themeTitle = computed(
  () =>
    `主题：${
      ui.themeMode === 'dark' ? '深色' : ui.themeMode === 'auto' ? '跟随系统' : '浅色'
    }（点击切换）`
)

watch(
  () => route.fullPath,
  () => {
    navOpen.value = false
  }
)

onMounted(() => system.start())
onUnmounted(() => system.stop())
</script>

<template>
  <div class="shell" :class="{ 'is-collapsed': ui.sidebarCollapsed }">
    <aside class="rail" aria-label="主导航">
      <RouterLink to="/" class="brand" title="大乐透工作台账">
        <span class="brand__seal num">DLT</span>
        <span class="brand__text">
          <strong>大乐透</strong>
          <em>工作台账</em>
        </span>
      </RouterLink>

      <nav class="rail__nav">
        <RouterLink
          v-for="(item, index) in primaryNav"
          :key="item.to"
          :to="item.to"
          class="nav"
          active-class="is-on"
          :title="item.hint"
        >
          <span class="nav__idx num">{{ String(index + 1).padStart(2, '0') }}</span>
          <AppIcon class="nav__icon" :name="iconFor(item.to)" :size="15" />
          <span class="nav__label">{{ item.label }}</span>
        </RouterLink>

        <div class="rail__rule" role="presentation" />

        <RouterLink
          v-for="item in secondaryNav"
          :key="item.to"
          :to="item.to"
          class="nav nav--sub"
          active-class="is-on"
          :title="item.hint"
        >
          <span class="nav__idx num">··</span>
          <AppIcon class="nav__icon" :name="iconFor(item.to)" :size="15" />
          <span class="nav__label">{{ item.label }}</span>
        </RouterLink>
      </nav>

      <div class="rail__foot">
        <button
          type="button"
          class="health"
          :class="healthClass"
          :title="system.error || '点击重新探测后端'"
          @click="system.refresh()"
        >
          <span class="health__dot" aria-hidden="true" />
          <span class="health__text">
            <strong>{{ healthLabel }}</strong>
            <em v-if="system.freshness">探测于 {{ system.freshness }}</em>
          </span>
        </button>

        <dl class="rail__meta">
          <div>
            <dt>数据</dt>
            <dd class="num">{{ periods ?? '—' }} 期</dd>
          </div>
          <div>
            <dt>接口</dt>
            <dd class="num">{{ version ?? '—' }}</dd>
          </div>
        </dl>

        <button
          type="button"
          class="collapse"
          :aria-label="ui.sidebarCollapsed ? '展开侧栏' : '收起侧栏'"
          :title="ui.sidebarCollapsed ? '展开侧栏' : '收起侧栏'"
          @click="ui.toggleSidebar()"
        >
          <span class="collapse__glyph num">{{ ui.sidebarCollapsed ? '»' : '«' }}</span>
        </button>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <button
          type="button"
          class="topbar__menu btn btn--quiet"
          aria-label="打开导航"
          @click="navOpen = true"
        >
          <AppIcon name="menu" :size="18" />
        </button>

        <h1 class="topbar__title">{{ pageTitle }}</h1>

        <div class="topbar__right">
          <span v-if="system.online === false" class="chip chip--warn">
            <span class="dot" aria-hidden="true" />离线
          </span>
          <button
            type="button"
            class="searchbtn"
            title="搜索与命令（⌘K）"
            @click="ui.paletteOpen = true"
          >
            <AppIcon name="search" :size="15" />
            <span>搜索 / 命令</span>
            <kbd class="kbd">⌘K</kbd>
          </button>
          <button
            type="button"
            class="btn btn--quiet topbar__icon"
            :title="themeTitle"
            :aria-label="themeTitle"
            @click="ui.cycleTheme()"
          >
            <AppIcon :name="themeIcon" :size="15" />
          </button>
        </div>
      </header>

      <div v-if="system.online === false" class="offline" role="alert">
        <span class="offline__text">
          连不上后端，页面上的数据不是实时的。请确认
          <code class="num">python -m backend.api.server</code>
          已在 6000 端口运行。
        </span>
        <button type="button" class="btn btn--sm" @click="system.refresh()">
          <AppIcon name="refresh" :size="14" />
          重新探测
        </button>
      </div>

      <main id="main" class="content">
        <slot />
      </main>
    </div>

    <Teleport to="body">
      <div v-if="navOpen" class="drawer" role="dialog" aria-modal="true" aria-label="导航">
        <button
          type="button"
          class="drawer__mask"
          aria-label="关闭导航"
          @click="navOpen = false"
        />
        <nav class="drawer__panel">
          <div class="drawer__head">
            <span class="brand__seal num">DLT</span>
            <strong>工作台账</strong>
          </div>
          <RouterLink
            v-for="(item, index) in [...primaryNav, ...secondaryNav]"
            :key="item.to"
            :to="item.to"
            class="nav"
            active-class="is-on"
            @click="navOpen = false"
          >
            <span class="nav__idx num">{{ String(index + 1).padStart(2, '0') }}</span>
            <AppIcon class="nav__icon" :name="iconFor(item.to)" :size="15" />
            <span class="nav__label">{{ item.label }}</span>
          </RouterLink>
        </nav>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.shell {
  display: grid;
  grid-template-columns: var(--sidebar-w) minmax(0, 1fr);
  min-height: 100vh;
  transition: grid-template-columns var(--dur-3) var(--ease);
}
.shell.is-collapsed {
  grid-template-columns: var(--sidebar-w-collapsed) minmax(0, 1fr);
}

/* ---------------- 侧栏 ---------------- */
.rail {
  position: sticky;
  top: 0;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: var(--stub);
  border-right: 1px solid var(--rule);
  overflow: hidden;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  height: var(--header-h);
  padding: 0 14px;
  border-bottom: 1px solid var(--rule);
  color: var(--text-1);
  text-decoration: none;
  flex: none;
}
.brand:hover {
  text-decoration: none;
}
.brand__seal {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border: 1.5px solid var(--stamp);
  border-radius: var(--r-1);
  color: var(--stamp);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.02em;
  flex: none;
}
.brand__text {
  display: flex;
  flex-direction: column;
  line-height: 1.15;
  min-width: 0;
}
.brand__text strong {
  font-size: var(--fs-14);
  font-weight: 600;
}
.brand__text em {
  font-family: var(--font-serif);
  font-style: normal;
  font-size: var(--fs-11);
  color: var(--text-3);
}

.rail__nav {
  display: flex;
  flex-direction: column;
  padding: var(--s-2) 8px;
  gap: 2px;
  flex: 1;
  min-height: 0;
  overflow-y: auto;
}

.nav {
  display: flex;
  align-items: center;
  gap: 10px;
  height: 38px;
  padding: 0 8px;
  border: 1px solid transparent;
  border-radius: var(--r-1);
  color: var(--text-2);
  text-decoration: none;
  font-size: var(--fs-13);
  transition: background-color var(--dur-1) var(--ease),
    color var(--dur-1) var(--ease);
  white-space: nowrap;
}
.nav:hover {
  background: var(--paper-2);
  color: var(--text-1);
  text-decoration: none;
}
.nav.is-on {
  background: var(--ink-block);
  color: var(--text-inv);
  border-color: var(--ink-block);
}
.nav.is-on .nav__idx {
  color: var(--text-inv);
  opacity: 0.55;
}
.nav__idx {
  width: 16px;
  font-size: var(--fs-11);
  color: var(--text-4);
  flex: none;
}
.nav__icon {
  width: 16px;
  height: 16px;
  flex: none;
  opacity: 0.85;
}
.nav__label {
  overflow: hidden;
  text-overflow: ellipsis;
}
.nav--sub .nav__idx {
  color: var(--rule);
}

.rail__rule {
  height: 1px;
  background: var(--rule);
  margin: var(--s-2) 6px;
}

.rail__foot {
  flex: none;
  border-top: 1px solid var(--rule);
  padding: 10px 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.health {
  display: flex;
  align-items: flex-start;
  gap: 7px;
  padding: 0;
  border: 0;
  background: none;
  text-align: left;
  cursor: pointer;
  color: var(--text-2);
}
.health__dot {
  width: 7px;
  height: 7px;
  border-radius: var(--r-full);
  background: var(--text-4);
  margin-top: 5px;
  flex: none;
}
.health.is-ok .health__dot {
  background: var(--green);
}
.health.is-down .health__dot {
  background: var(--err);
}
.health__text {
  display: flex;
  flex-direction: column;
  line-height: 1.35;
  min-width: 0;
}
.health__text strong {
  font-size: var(--fs-12);
  font-weight: 500;
}
.health.is-down .health__text strong {
  color: var(--err);
}
.health__text em {
  font-style: normal;
  font-size: var(--fs-11);
  color: var(--text-4);
  font-variant-numeric: tabular-nums;
}

.rail__meta {
  display: flex;
  gap: 14px;
  margin: 0;
}
.rail__meta div {
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.rail__meta dt {
  font-size: var(--fs-11);
  color: var(--text-4);
}
.rail__meta dd {
  margin: 0;
  font-size: var(--fs-11);
  color: var(--text-2);
}

.collapse {
  align-self: flex-start;
  border: 1px solid var(--rule-hair);
  background: var(--paper);
  color: var(--text-3);
  width: 24px;
  height: 24px;
  border-radius: var(--r-1);
  cursor: pointer;
  font-size: 11px;
  line-height: 1;
}
.collapse:hover {
  color: var(--text-1);
  border-color: var(--rule-strong);
}

/* 折叠态：只留图形 */
.is-collapsed .brand__text,
.is-collapsed .nav__label,
.is-collapsed .nav__idx,
.is-collapsed .health__text,
.is-collapsed .rail__meta {
  display: none;
}
.is-collapsed .brand {
  justify-content: center;
  padding: 0;
}
.is-collapsed .nav {
  justify-content: center;
  padding: 0;
}
.is-collapsed .rail__foot {
  align-items: center;
  padding: 10px 0 12px;
}
.is-collapsed .health {
  justify-content: center;
}
.is-collapsed .health__dot {
  margin-top: 0;
}
.is-collapsed .collapse__glyph {
  display: inline-block;
}

/* ---------------- 主区 ---------------- */
.main {
  min-width: 0;
  display: flex;
  flex-direction: column;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: var(--z-header);
  height: var(--header-h);
  display: flex;
  align-items: center;
  gap: var(--s-3);
  padding: 0 var(--page-pad);
  background: var(--paper);
  border-bottom: 1px solid var(--rule);
}
.topbar__title {
  font-size: var(--fs-16);
  font-weight: 600;
  letter-spacing: 0;
}
.topbar__right {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: var(--s-2);
}
.topbar__menu {
  display: none;
}
.topbar__icon {
  width: 30px;
  padding: 0;
}
.topbar__icon :deep(.n-icon) {
  font-size: 16px;
}

.searchbtn {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 30px;
  padding: 0 8px 0 10px;
  border: 1px solid var(--rule-hair);
  border-radius: var(--r-1);
  background: var(--paper-2);
  color: var(--text-3);
  font-size: var(--fs-12);
  cursor: pointer;
}
.searchbtn:hover {
  border-color: var(--rule);
  color: var(--text-2);
}
.searchbtn :deep(.n-icon) {
  font-size: 14px;
}

.offline {
  display: flex;
  align-items: center;
  gap: var(--s-3);
  padding: 8px var(--page-pad);
  background: var(--ochre-soft);
  border-bottom: 1px solid var(--ochre);
  color: var(--text-1);
  font-size: var(--fs-12);
}
.offline__text {
  flex: 1;
  min-width: 0;
}
.offline code {
  font-family: var(--font-num);
  font-size: var(--fs-11);
  background: var(--paper);
  border: 1px solid var(--rule-hair);
  border-radius: var(--r-1);
  padding: 1px 4px;
}

.content {
  flex: 1;
  min-width: 0;
}

/* ---------------- 移动端抽屉 ---------------- */
.drawer {
  position: fixed;
  inset: 0;
  z-index: var(--z-drawer);
  display: flex;
}
.drawer__mask {
  position: absolute;
  inset: 0;
  border: 0;
  background: rgba(25, 26, 22, 0.42);
  cursor: pointer;
}
.drawer__panel {
  position: relative;
  width: 232px;
  background: var(--stub);
  border-right: 1px solid var(--rule);
  display: flex;
  flex-direction: column;
  padding-bottom: var(--s-4);
  animation: fade-in var(--dur-2) var(--ease-out) both;
  overflow-y: auto;
}
.drawer__head {
  display: flex;
  align-items: center;
  gap: 10px;
  height: var(--header-h);
  padding: 0 14px;
  border-bottom: 1px solid var(--rule);
  font-size: var(--fs-13);
}
.drawer__panel .nav {
  margin: 0 8px;
}

@media (max-width: 900px) {
  .shell,
  .shell.is-collapsed {
    grid-template-columns: minmax(0, 1fr);
  }
  .rail {
    display: none;
  }
  .topbar__menu {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    padding: 0;
  }
  .searchbtn span {
    display: none;
  }
  .searchbtn .kbd {
    display: none;
  }
}

@media (max-width: 620px) {
  .topbar {
    padding: 0 var(--s-3);
    gap: var(--s-2);
  }
  .topbar__title {
    font-size: var(--fs-14);
  }
}
</style>