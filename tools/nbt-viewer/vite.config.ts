import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? '/',
  server: {
    allowedHosts: (process.env.VITE_ALLOWED_HOSTS
      ?? process.env.__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS
      ?? '').split(',').map(host => host.trim()).filter(Boolean),
  },
  build: {
    rollupOptions: {
      // Two pages: the NBT viewer at `/` and the Lean formalization page at `/formal/`
      // (docs/formal_site_design.md). Each entry gets its own bundle.
      input: {
        main: resolve(__dirname, 'index.html'),
        formal: resolve(__dirname, 'formal/index.html'),
      },
    },
  },
});
