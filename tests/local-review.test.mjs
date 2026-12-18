import test from 'node:test';
import assert from 'node:assert/strict';
import { renderReview, inventory } from '../scripts/local-review.mjs';

const item = { title: '页面一', source: 'old.md', slug: 'one', hash: 'abcd' };
const other = { title: '草稿', source: 'two.md', slug: 'two', hash: 'ef01', status: 'draft' };
const tick = text => text.replace('- [ ]', '- [x]');

test('审阅清单按稳定网址保留勾选、行尾备注与独立笔记', () => {
  const old = tick(renderReview([item])).replace('abcd -->', 'abcd --> 备注') + '\n- [ ] 待讨论\n';
  const pages = [other, { ...item, source: 'new.md' }];
  const next = renderReview(pages, old);
  assert.match(next, /已审 \*\*1 \/ 2/);
  assert.match(next, /- \[x\] \[页面一\]\(new.md\).*备注/);
  assert.match(next, /- \[ \] \[草稿\]\(two.md\) · 草稿/);
  assert.ok(next.endsWith('- [ ] 待讨论\n'));
  assert.equal(renderReview(pages, next), next);
});

test('原件更新后需要复核，重新勾选后生效，移出与恢复保留状态', () => {
  const pages = [{ ...item, hash: 'aaaa' }];
  const pending = renderReview(pages, tick(renderReview([item])));
  assert.match(pending, /- \[ \].*旧版已审，待复核/);
  assert.equal(renderReview(pages, pending), pending);
  const done = renderReview(pages, tick(pending));
  assert.doesNotMatch(done, /旧版已审/);
  const archive = renderReview([], done);
  assert.match(archive, /已移出目录\n\n- \[x\]/);
  assert.equal(renderReview(pages, archive), done);
});

test('异常标记和重复页面中断刷新，避免覆盖记录', () => {
  assert.throws(() => renderReview([item], '手写笔记'));
  assert.throws(() => renderReview([item], tick(renderReview([item])).replace('kt:one', 'one')));
  assert.throws(() => renderReview([item, item]));
});

test('技术原件、导读、路径与项目各出现一次，预览指向稳定网址', () => {
  const pages = inventory();
  const result = renderReview(pages);
  assert.equal(result.match(/^- \[ \]/gm).length, pages.length);
  assert.equal(renderReview(pages, result), result);
  assert.match(result, /tech_stack\/.*00_lidar-and-depth-projection\.md/);
  assert.match(result, /src\/content\/docs\/projects\/reward-shaper.md/);
  assert.match(result, /src\/content\/docs\/learning-paths\/model-based-control.mdx/);
  assert.doesNotMatch(result, /\/404\.md/);
  for (const { slug, source, status } of pages) {
    assert.ok(result.includes('](' + source + ')'));
    if (status !== 'draft') assert.ok(result.includes('4321/knowledge-tree/' + (slug ? slug + '/' : '') + ')'));
  }
});
