import { test, expect } from '@playwright/test';
import { readFileSync, readdirSync } from 'node:fs';

const map = JSON.parse(readFileSync(new URL('../../src/data/content-map.json', import.meta.url), 'utf8'));
const articles = map.entries.filter(entry => entry.status === 'published').map(entry => entry.slug);
const projects = readdirSync(new URL('../../src/content/docs/projects/', import.meta.url))
  .filter(file => file.endsWith('.md') && file !== 'index.md')
  .map(file => 'projects/' + file.slice(0, -3));

// Check computed styles on the static site. Valid TeX can still produce broken
// output when the renderer and its stylesheet use different class names.
test('全站公式的重音定位、角标比例与窄屏排版', async ({ page }) => {
  test.setTimeout(180_000);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 320, height: 800 });
  let formulas = 0, scripts = 0, accents = 0;
  for (const slug of [...articles, ...projects]) {
    const response = await page.goto(slug + '/', { waitUntil: 'domcontentloaded' });
    expect(response.ok(), slug).toBe(true);
    const result = await page.evaluate(async () => {
      const content = document.querySelector('.sl-markdown-content');
      content.querySelectorAll('details').forEach(d => { d.open = true; });
      await document.fonts.ready;
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const math = content.querySelectorAll('.katex');
      const accents = content.querySelectorAll('.katex .accent-body');
      const scripts = content.querySelectorAll('.katex .sizing:is(.reset-size6.size3, .reset-size6.size1, .reset-size3.size1)');
      const problems = new Set();
      if (content.querySelector('.katex-error')) problems.add('解析错误');
      if (content.querySelectorAll('.katex-mathml math').length !== math.length) problems.add('缺少数学语义');
      for (const dot of accents) {
        if (getComputedStyle(dot).position === 'static') problems.add('重音失去定位');
      }
      const size = el => parseFloat(getComputedStyle(el).fontSize);
      for (const el of scripts) {
        const expected = el.classList.contains('reset-size3') ? 5 / 7
          : el.classList.contains('size3') ? 0.7 : 0.5;
        if (Math.abs(size(el) / size(el.parentElement) - expected) > 0.01) problems.add('角标缩放错误');
      }
      for (const el of content.querySelectorAll('.katex-display')) {
        if (el.clientWidth && (el.scrollWidth > el.clientWidth) !== (el.tabIndex === 0)) {
          problems.add('公式与键盘焦点不匹配');
        }
      }
      if (document.documentElement.scrollWidth > innerWidth + 1) problems.add('页面横向溢出');
      return { formulas: math.length, scripts: scripts.length, accents: accents.length, problems: [...problems] };
    });
    formulas += result.formulas;
    scripts += result.scripts;
    accents += result.accents;
    expect.soft(result.problems, slug).toEqual([]);
  }
  console.log({ articles: articles.length, projects: projects.length, formulas, scripts, accents });
  for (const count of [formulas, scripts, accents]) expect(count).toBeGreaterThan(0);
});
