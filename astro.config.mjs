import { defineConfig } from 'astro/config';
import tailwind from '@astrojs/tailwind';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { rehypeStripCodeBackticks } from './src/plugins/rehype-strip-code-backticks.js';

// https://astro.build/config
export default defineConfig({
  site: 'https://jyan0311.github.io',
  integrations: [tailwind()],
  markdown: {
    remarkPlugins: [remarkGfm, remarkMath],
    rehypePlugins: [rehypeKatex, rehypeStripCodeBackticks],
  },
});
