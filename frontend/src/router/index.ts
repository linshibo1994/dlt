import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'workbench',
      component: () => import('@/views/Workbench.vue'),
      meta: { title: '工作台' }
    },
    {
      path: '/predict',
      name: 'forecast',
      component: () => import('@/views/Forecast.vue'),
      meta: { title: '预测' }
    },
    {
      path: '/verify',
      name: 'verify',
      component: () => import('@/views/Verify.vue'),
      meta: { title: '验证' }
    },
    {
      path: '/data',
      name: 'data',
      component: () => import('@/views/DataVault.vue'),
      meta: { title: '数据' }
    },
    {
      path: '/lab',
      name: 'lab',
      component: () => import('@/views/Lab.vue'),
      meta: { title: '实验室' }
    },
    {
      path: '/run/:runId',
      name: 'run-receipt',
      component: () => import('@/views/RunReceipt.vue'),
      meta: { title: '运行存证' }
    },
    {
      path: '/settings',
      name: 'settings',
      component: () => import('@/views/Settings.vue'),
      meta: { title: '设置' }
    },

    /* 旧信息架构 → 新入口，保留书签与外部链接可用 */
    { path: '/dashboard', redirect: '/' },
    { path: '/history', redirect: { path: '/data', query: { tab: 'records' } } },
    { path: '/analysis', redirect: { path: '/data', query: { tab: 'topic' } } },
    { path: '/compare', redirect: '/verify' },
    { path: '/testing', redirect: '/lab' },
    { path: '/:pathMatch(.*)*', redirect: '/' }
  ],
  scrollBehavior(to, from, savedPosition) {
    if (savedPosition) return savedPosition
    if (to.path === from.path) return {}
    return { top: 0 }
  }
})

router.afterEach((to) => {
  const title = (to.meta.title as string) || '工作台账'
  document.title = `${title} · 大乐透工作台账`
})

export default router