import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5175,
    proxy: {
      '/analyse': {
        target:       'http://localhost:8000',
        changeOrigin: true,
        ws:           false,
        // SSE needs these settings to work through Vite proxy
        configure: (proxy) => {
          proxy.on('error', (err) => {
            // suppress ECONNRESET — normal for SSE when stream ends
            if (err.code !== 'ECONNRESET') {
              console.error('proxy error', err)
            }
          })
        },
      },
      '/papers': {
        target:       'http://localhost:8000',
        changeOrigin: true,
      },
      '/report': {
        target:       'http://localhost:8000',
        changeOrigin: true,
      },
      '/health': {
        target:       'http://localhost:8000',
        changeOrigin: true,
      },
    }
  }
})