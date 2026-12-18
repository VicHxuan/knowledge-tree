import assert from 'node:assert/strict';
import test from 'node:test';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, existsSync, rmSync, writeFileSync } from 'node:fs';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { reviewApi } from '../scripts/review-api.mjs';
import { renderReview } from '../scripts/local-review.mjs';

const endpoint = '/knowledge-tree/__review';
const change = ({ slug, hash, status }, checked = true) => ({ slug, hash, from: status, checked });

async function fixture(t) {
  const directory = mkdtempSync(join(tmpdir(), 'kt-review-'));
  const file = join(directory, 'REVIEW.md');
  const pages = [
    { slug: 'mathematics', source: 'docs/mathematics/index.mdx', title: '数学', hash: '101' },
    { slug: 'mathematics/basic', source: 'docs/mathematics/basic/index.mdx', title: '基础', hash: '102' },
    { slug: 'mathematics/basic/one', source: 'tech_stack/01_one.md', title: '一', hash: '103', status: 'published' },
    { slug: '', source: 'docs/index.mdx', title: '首页', hash: '104' },
  ];
  const handle = reviewApi({ directory, getPages: () => pages });
  const server = createServer((req, res) => handle(req, res, () => res.writeHead(404).end()));
  t.after(() => {
    server.close();
    rmSync(directory, { recursive: true, force: true });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  const url = origin + endpoint;
  const get = async () => (await (await fetch(url)).json()).entries;
  const post = changes => fetch(url, { method: 'POST', headers: { origin, 'content-type': 'application/json' }, body: JSON.stringify({ changes }) });
  return { file, pages, url, origin, get, post };
}

test('本地审阅接口按目录返回页面，第一次保存创建清单，撤销勾选可持久化', async t => {
  const { file, get, post, url } = await fixture(t);
  assert.equal((await fetch(url + '-other')).status, 404);
  const initial = await fetch(url);
  assert.equal(initial.headers.get('cache-control'), 'no-store');
  const { entries } = await initial.json();
  assert.deepEqual(entries.map(e => [e.group, e.section]), [
    ['数学', ''], ['数学', '基础'], ['数学', '基础'], ['网站入口', ''],
  ]);
  assert.equal(existsSync(file), false);
  const saved = await post([change(entries[2]), change(entries[3])]);
  assert.equal(saved.status, 200);
  const next = (await saved.json()).entries;
  assert.deepEqual(next, await get());
  const text = readFileSync(file, 'utf8');
  assert.match(text, /已审 \*\*2 \/ 4/);
  assert.match(text, /- \[x\] \[一\]/);
  assert.match(text, /- \[x\] \[首页\]/);
  assert.match(text, /http:\/\/127.0.0.1:4321\/knowledge-tree\/review\//);
  assert.equal((await post([change(next[2], false)])).status, 200);
  assert.equal((await get())[2].status, 'pending');
  assert.match(readFileSync(file, 'utf8'), /已审 \*\*1 \/ 4/);
});

test('保留手工标记、局部备注、已移出目录的记录及私有笔记，响应只返回目录', async t => {
  const { file, pages, get, post } = await fixture(t);
  const retired = { slug: 'removed', source: 'old.md', title: '已移出', hash: '010' };
  const before = renderReview([...pages, retired]).replace('- [ ]', '- [x]').replace('102 -->', '102 --> 私有备注');
  writeFileSync(file, before + '\n手写内容\n- [ ] 私有事项\n');
  const rows = await get();
  assert.equal(rows[0].status, 'reviewed');
  assert.equal(rows.length, 4);
  const response = await post([change(rows[1])]);
  assert.equal(response.status, 200);
  assert.doesNotMatch(await response.text(), /私有|手写内容|已移出/);
  const text = readFileSync(file, 'utf8');
  assert.match(text, /102 --> 私有备注/);
  assert.match(text, /## 已移出目录\n\n- \[ \] \[已移出\]/);
  assert.ok(text.endsWith('\n手写内容\n- [ ] 私有事项\n'));
});

test('两页并发勾选可合并，同一条目状态或正文变更时整批拒绝写入', async t => {
  const { file, get, post, pages } = await fixture(t);
  const initial = await get();
  const results = await Promise.all([post([change(initial[1])]), post([change(initial[2])])]);
  assert.deepEqual(results.map(r => r.status), [200, 200]);
  const saved = await get();
  assert.deepEqual(saved.map(e => e.status), ['pending', 'reviewed', 'reviewed', 'pending']);
  const before = readFileSync(file, 'utf8');
  assert.equal((await post([change(initial[0]), change(initial[1])])).status, 409);
  pages[2].hash = 'abcd';
  assert.equal((await post([change(saved[2], false)])).status, 409);
  pages[0].title = '数学基础';
  assert.equal((await post([change(saved[0])])).status, 409);
  assert.equal(readFileSync(file, 'utf8'), before);
  const stale = await get();
  assert.equal(stale[2].status, 'stale');
  assert.equal((await post([change(stale[2])])).status, 200);
  assert.equal((await get())[2].status, 'reviewed');
  assert.equal(existsSync(file + '.tmp'), false);
});

test('跨源、格式错误、重复和超长请求无法改动私有清单', async t => {
  const { file, url, post, get, origin } = await fixture(t);
  const [one] = await get();
  const foreign = 'https://example.com';
  assert.equal((await fetch(url, { headers: { origin: foreign } })).status, 403);
  for (const headers of [{}, { origin: foreign }]) {
    assert.equal((await fetch(url, { method: 'POST', headers })).status, 403);
  }
  assert.equal((await fetch(url, { method: 'POST', headers: { origin } })).status, 415);
  const request = body => fetch(url, { method: 'POST', headers: { origin, 'content-type': 'application/json' }, body });
  assert.equal((await request('{')).status, 400);
  assert.equal((await request('x'.repeat(130 * 1024))).status, 413);
  assert.equal((await post([change(one), change(one)])).status, 400);
  assert.equal((await post([{ ...change(one), source: '../other.md' }])).status, 400);
  assert.equal((await post([change(one, 'false')])).status, 400);
  assert.equal(existsSync(file), false);
  writeFileSync(file, '手写内容');
  const failure = await post([change(one)]);
  assert.equal(failure.status, 500);
  assert.doesNotMatch(await failure.text(), /手写内容/);
  assert.equal(readFileSync(file, 'utf8'), '手写内容');
});
