import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

/**
 * 后端固定监听 127.0.0.1:6000。
 * 用 127.0.0.1 而不是 localhost：Node 18+ 会优先解析到 ::1，
 * 后端只绑 IPv4 时就会 ECONNREFUSED，表现为页面全是 500。
 * 连不上时返回 502 + JSON，让前端能显示「无法连接后端」而不是一串英文。
 */
const BACKEND = process.env.DLT_API_TARGET || 'http://127.0.0.1:6000'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')
    }
  },
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: BACKEND,
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on('error', (error, _req, res) => {
            const detail = String((error as Error).message || error)
            if ('writeHead' in res && !res.headersSent) {
              res.writeHead(502, { 'Content-Type': 'application/json; charset=utf-8' })
              res.end(
                JSON.stringify({
                  success: false,
                  data: null,
                  message: `无法连接后端（${BACKEND}）：${detail}。请确认已启动 python -m backend.api.server。`
                })
              )
            }
          })
        }
      }
    }
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return
          if (id.includes('echarts') || id.includes('zrender')) return 'vendor-echarts'
          if (
            id.includes('naive-ui') ||
            id.includes('vueuc') ||
            id.includes('seemly') ||
            id.includes('css-render') ||
            id.includes('treemate') ||
            id.includes('vdirs') ||
            id.includes('vooks') ||
            id.includes('evtd')
          ) {
            return 'vendor-naive'
          }
          if (id.includes('@vue') || /node_modules\/vue\//.test(id) || id.includes('vue-router') || id.includes('pinia')) {
            return 'vendor-vue'
          }
          return 'vendor'
        }
      }
    }
  }
})