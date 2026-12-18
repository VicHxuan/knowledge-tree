import { reviewApi } from './review-api.mjs';

// Only the local dev server has a review route. No island, endpoints or links in the static site.
export default function reviewDev() {
  return {
    name: 'knowledge-tree-local-review',
    hooks: {
      'astro:config:setup'({ command, injectRoute, updateConfig }) {
        if (command !== 'dev') return;
        injectRoute({ pattern: '/review', entrypoint: './src/review/Review.astro' });
        const records = ['**/REVIEW.md', '**/REVIEW.md.tmp'];
        updateConfig({ vite: {
          // A concurrent Astro build can replace the dev JSX runtime with one lacking jsxDEV.
          cacheDir: 'node_modules/.vite-dev',
          server: {
            watch: { ignored: records },
            // Custom deny lists replace the Vite defaults. Retain those patterns as well.
            fs: { deny: ['.env', '.env.*', '*.{crt,pem,key,p12,pfx,cer,der}', '.npmrc', '.yarnrc.yml', '**/.git/**', ...records] },
          },
          plugins: [{
            name: 'knowledge-tree-review-api',
            enforce: 'pre',
            configureServer(server) {
              server.middlewares.use(reviewApi());
            },
          }],
        } });
      },
    },
  };
}
