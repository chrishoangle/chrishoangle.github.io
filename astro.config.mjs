import { defineConfig } from 'astro/config';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  site: 'https://chrishoangle.github.io',
  redirects: {
    '/about': '/',
    '/travel': '/life#travel',
    '/music': '/life#music',
  },
  vite: { plugins: [tailwindcss()] },
});
