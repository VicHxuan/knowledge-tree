import { defineConfig } from '@playwright/test';
import browserConfig from '../playwright.config.mjs';

// The review route exists only on a running local dev server.
export default defineConfig({
  testDir: '.',
  testMatch: 'review-ui.spec.mjs',
  outputDir: '../test-results/review',
  reporter: 'list',
  use: {
    ...browserConfig.use,
    baseURL: (process.env.KT_REVIEW_URL || 'http://127.0.0.1:4321/knowledge-tree/').replace(/\/?$/, '/'),
    serviceWorkers: 'block',
  },
});
