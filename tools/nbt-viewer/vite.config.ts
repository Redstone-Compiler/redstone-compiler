import { defineConfig } from 'vite';

export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? '/',
  server: {
    allowedHosts: (process.env.VITE_ALLOWED_HOSTS
      ?? process.env.__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS
      ?? '').split(',').map(host => host.trim()).filter(Boolean),
  },
});
