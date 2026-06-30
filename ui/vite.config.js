import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/sessions': 'http://api:8000',
      '/documents': 'http://api:8000',
      '/chat': 'http://api:8000',
      '/eval': 'http://api:8000',
      '/health': 'http://api:8000',
    }
  }
})
