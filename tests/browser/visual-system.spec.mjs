import { test, expect } from '@playwright/test';
import { DOMAINS } from '../../src/data/domains.mjs';
import AxeBuilder from '@axe-core/playwright';

const routes = ['', 'learning-based-planning/rl-algorithms/model-free-rl/ppo/', 'learning-based-planning/rl-algorithms/model-free-rl/sac/', 'learning-based-planning/rl-algorithms/model-free-rl/dqn/', 'classical-planning-control/', 'llm-base/', 'learning-paths/', 'papers/', 'bookmarks/', 'knowledge-map/'];

for (const theme of ['light', 'dark']) {
  test(`${theme}：核心页面保持可读、无横向溢出、满足 WCAG AA`, async ({ page }) => {
    test.setTimeout(120_000);
    await page.emulateMedia({ colorScheme: theme, reducedMotion: 'reduce' });
    for (const route of routes) {
      await page.goto(route || './');
      await expect(page.locator('main h1')).toHaveCount(1);
      await page.evaluate(() => document.fonts.ready);
      const a11y = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
      expect.soft(a11y.violations.map(v => ({ id: v.id, nodes: v.nodes.map(n => n.target) })), route).toEqual([]);
      for (const width of [1440, 1024, 768, 390, 320]) {
        await page.setViewportSize({ width, height: 900 });
        await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), { message: `${route} at ${width}px` }).toBe(true);
      }
      await page.setViewportSize({ width: 1440, height: 900 });
    }
  });
}

test('首页目录、阅读入口与搜索可通过键盘使用', async ({ page }) => {
  await page.goto('./');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('无人机规划与控制');
  await expect(page.locator('.kt-domain-index li')).toHaveCount(DOMAINS.length);
  await page.getByRole('link', { name: '阅读算法解析' }).focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/ppo\/$/);
  await page.locator('site-search button[data-open-modal]').click();
  const search = page.locator('.pagefind-ui__search-input');
  await expect(search).toBeVisible();
  await search.fill('PPO');
  await expect(page.locator('.pagefind-ui__result-link').first()).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.locator('site-search dialog')).not.toBeVisible();
});

test('200% 缩放后的阅读栏仍可操作，主题选择保持一致', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('learning-based-planning/rl-algorithms/model-free-rl/ppo/');
  // 200% text-size zoom stresses CJK wrapping and controls without changing device pixels.
  await page.addStyleTag({ content: 'html { font-size: 200% !important; }' });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  await page.getByRole('button', { name: '展开全部细节', exact: true }).click();
  expect(await page.locator('details.kt-derivation:not([open])').count()).toBe(0);
  await page.locator('starlight-theme-select select:visible').selectOption('dark');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});


test('四旋翼姿态推导的导数点对准主符号，行内与独立公式的下标逐级缩小', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('real-flight/quadrotor-dynamics-and-control-modeling/#quad-attitude-kinematics');
  const section = page.locator('#quad-attitude-kinematics[open]');
  await expect(section.locator('.katex-display').first()).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  // Measure glyphs, not the zero-width box KaTeX uses to position the accent.
  const offsets = await section.locator('.katex-display').first().locator('.accent-body').evaluateAll(dots => {
    const center = element => {
      const rect = element.getBoundingClientRect();
      return rect.x + rect.width / 2;
    };
    return dots.map(dot => {
      const base = dot.closest('.vlist').querySelector('.mathnormal');
      return Math.abs(center(dot.firstElementChild) - center(base)) / parseFloat(getComputedStyle(base).fontSize);
    });
  });
  // The italic R has a built-in slant correction. The dot on b is centered.
  expect(offsets.length).toBeGreaterThan(0);
  expect.soft(offsets[0]).toBeLessThan(0.04);
  expect.soft(Math.max(...offsets)).toBeLessThan(0.12);
  for (const selector of ['p .katex', '.katex-display .katex']) {
    const ratio = await section.locator(selector).first().evaluate(math => {
      const size = node => parseFloat(getComputedStyle(node).fontSize);
      return size(math.querySelector('.msupsub .mathnormal')) / size(math);
    });
    expect.soft(ratio).toBeCloseTo(0.7, 2);
  }
  const nested = page.locator('.katex-html .msupsub .msupsub .mathnormal').first();
  const ratio = await nested.evaluate(node =>
    parseFloat(getComputedStyle(node).fontSize) / parseFloat(getComputedStyle(node.closest('.katex')).fontSize));
  expect(ratio).toBeCloseTo(0.5, 2);

  // At this width the last b_W in the opening paragraph sits on a line break.
  await page.setViewportSize({ width: 390, height: 844 });
  const pairs = await section.locator('p').first().locator('.katex-html').evaluateAll(formulas =>
    formulas.map(formula => {
      const base = formula.querySelector('.mathnormal').getBoundingClientRect();
      const sub = formula.querySelector('.msupsub .mathnormal').getBoundingClientRect();
      return sub.top > base.top && sub.top < base.bottom;
    }));
  expect(pairs.length).toBeGreaterThan(0);
  expect(pairs.every(Boolean)).toBe(true);
});

test('窄屏可从文章的前置知识进入关联图谱并返回文章', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const slug = 'llm-base/agent-systems/agent-harness-and-skills';
  await page.goto(slug + '/');
  const relations = page.getByRole('navigation', { name: '知识关联' });
  await expect(relations.getByRole('link', { name: '智能体执行循环' })).toBeVisible();
  await relations.getByRole('link', { name: '在图谱中查看' }).click();
  const detail = page.getByRole('complementary', { name: '知识点详情' });
  await expect(detail.getByRole('heading', { name: '智能体运行框架与技能' })).toBeVisible();
  await detail.getByRole('link', { name: '打开页面' }).click();
  await expect(page).toHaveURL(new RegExp(slug + '/$'));
});
