import { test as base, expect } from '@playwright/test';

const topic = 'classical-planning-control/perception-slam/';
const chapter = { group: '传统规划控制', section: '感知与 SLAM', draft: false };
const lidar = {
  ...chapter, slug: topic + 'lidar-and-depth-projection', title: '激光雷达与深度图表示',
  source: 'tech_stack/02_classical-planning-control/01_perception-slam/00_lidar-and-depth-projection.md',
  hash: '0123456789abcdef', status: 'pending',
};
const kalman = {
  ...chapter, slug: topic + 'kalman-filters', title: '贝叶斯滤波与卡尔曼滤波',
  source: 'tech_stack/02_classical-planning-control/01_perception-slam/01_kalman-filters.md',
  hash: '123456789abcdef0', status: 'stale',
};
const home = {
  slug: '', title: '首页', source: 'src/content/docs/index.mdx', hash: '23456789abcdef01',
  group: '网站入口', section: '', status: 'reviewed', draft: false,
};

const test = base.extend({
  review: [async ({ context, baseURL }, use) => {
    const api = new URL('__review', baseURL);
    const mock = { posts: [], conflict: false };
    const entries = [lidar, kalman, home].map(entry => ({ ...entry }));
    // Guard every tab, including unexpected write URLs, so tests never edit REVIEW.md.
    await context.route('**/*', route => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.origin !== api.origin || url.pathname !== api.pathname) {
        return request.method() === 'GET' ? route.continue() : route.abort();
      }
      if (request.method() === 'POST') {
        const body = request.postDataJSON();
        mock.posts.push(body);
        if (mock.conflict) return route.fulfill({ status: 409, json: { error: '审阅记录已变化，请重新加载。' } });
        for (const change of body.changes) {
          const entry = entries.find(row => row.slug === change.slug);
          entry.status = change.checked ? 'reviewed' : 'pending';
        }
      } else if (request.method() !== 'GET') return route.abort();
      return route.fulfill({ json: { entries } });
    });
    await use(mock);
  }, { auto: true }],
});

const checkbox = (page, entry) => page.getByRole('checkbox', { name: entry.title });
const save = page => page.getByRole('button', { name: /^保存/ });
const patch = (entry, checked) => ({ changes: [{ slug: entry.slug, hash: entry.hash, from: entry.status, checked }] });

test('清单读取完成后再启用筛选，保留链接中的搜索条件', async ({ page }) => {
  const gate = Promise.withResolvers();
  await page.route('**/__review', async route => {
    await gate.promise;
    await route.fallback();
  });
  const search = page.getByRole('searchbox');
  try {
    await page.goto('review/?q=激光雷达');
    await expect(page.getByText('正在读取本地清单…')).toBeVisible();
    await expect(search).toBeDisabled();
    await expect(page.getByRole('button', { name: /^已审/ })).toBeDisabled();
  } finally {
    gate.resolve();
  }
  await expect(search).toBeEnabled();
  await expect(search).toHaveValue('激光雷达');
  await expect(checkbox(page, lidar)).toBeVisible();
  await expect(page.getByRole('checkbox')).toHaveCount(1);
});

test('按标题筛选，Ctrl+S 保存勾选，刷新后清单保留已审状态', async ({ page, review }) => {
  await page.goto('review/');
  await expect(checkbox(page, kalman)).toBeVisible();
  await page.getByRole('searchbox').fill('激光雷达');
  await expect(checkbox(page, kalman)).toHaveCount(0);
  await checkbox(page, lidar).check();
  await expect(save(page)).toBeEnabled();
  expect(review.posts).toEqual([]);
  await page.keyboard.press('Control+s');
  await expect.poll(() => review.posts).toEqual([patch(lidar, true)]);
  await expect(save(page)).toBeDisabled();
  await expect(checkbox(page, lidar)).toBeFocused();
  await page.reload();
  await expect(checkbox(page, lidar)).toBeChecked();
});

test('筛选后的批量勾选可撤销，保存只提交可见的两条变更', async ({ page, review }) => {
  await page.goto('review/');
  await page.getByRole('searchbox').fill('感知与 SLAM');
  const batch = page.getByRole('button', { name: '全选结果' });
  await batch.click();
  await expect(page.getByRole('checkbox', { checked: true })).toHaveCount(2);
  await page.getByRole('button', { name: '撤销' }).click();
  await expect(save(page)).toBeDisabled();
  await expect(page.getByRole('checkbox', { checked: true })).toHaveCount(0);
  await batch.click();
  await page.keyboard.press('Meta+s');
  await expect.poll(() => review.posts).toEqual([{ changes: [patch(lidar, true).changes[0], patch(kalman, true).changes[0]] }]);
  await expect(page.getByText('已保存到本机')).toBeVisible();
  await page.getByRole('button', { name: /^待复核/ }).click();
  await expect(page.getByText('没有符合条件的页面。')).toBeVisible();
  await page.getByRole('button', { name: '清除筛选' }).click();
  await expect(page.getByRole('checkbox', { checked: true })).toHaveCount(3);
});

test('保存冲突保留待提交的复审勾选并显示错误', async ({ page, review }) => {
  review.conflict = true;
  await page.goto('review/');
  await checkbox(page, kalman).check();
  await page.keyboard.press('Control+s');
  await expect(page.getByRole('alert')).toContainText('审阅记录已变化');
  expect(review.posts).toEqual([patch(kalman, true)]);
  await expect(checkbox(page, kalman)).toBeChecked();
  await expect(save(page)).toBeEnabled();
});

test('窄屏无横向溢出，可用保存按钮撤销首页标记', async ({ page, review }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('review/');
  await expect(checkbox(page, home)).toBeChecked();
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
  }
  await checkbox(page, home).uncheck();
  await save(page).click();
  await expect.poll(() => review.posts).toEqual([patch(home, false)]);
  await expect(save(page)).toBeDisabled();
  await page.reload();
  await expect(checkbox(page, home)).toBeChecked({ checked: false });
});
