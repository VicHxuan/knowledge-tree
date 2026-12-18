import { createHash } from 'node:crypto';
import { closeSync, existsSync, globSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DOMAINS } from '../src/data/domains.mjs';
import { SITE_BASE } from './lib/docs-model.mjs';
import { GENERATED_MARKER } from './lib/generated-files.mjs';

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const NOTES = '<!-- kt-review-notes -->';
const read = path => readFileSync(join(ROOT, path), 'utf8');
const digest = text => createHash('sha256').update(text.replaceAll('\r\n', '\n')).digest('hex').slice(0, 16);

export function inventory() {
  const { entries } = JSON.parse(read('src/data/content-map.json'));
  const generated = new Set(entries.map(e => e.output));
  const pages = entries.map(({ source, slug, title, order, status }) =>
    ({ source, slug, title, order, status, hash: digest(read(source)) }));
  for (const source of globSync('src/content/docs/**/*.{md,mdx}', { cwd: ROOT })) {
    if (generated.has(source) || source.endsWith('/404.md')) continue;
    const body = read(source);
    if (body.includes(GENERATED_MARKER)) continue;
    const front = body.split(/^---\s*$/m)[1] ?? '';
    const title = front.match(/^title:\s*(.+)$/m)?.[1].trim().replace(/^["']|["']$/g, '');
    if (!title) throw new Error('页面缺少标题 ' + source);
    const slug = source.slice('src/content/docs/'.length).replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '');
    const order = Number(front.match(/^\s+order:\s*(\d+)/m)?.[1] ?? 999);
    pages.push({ source, slug, title, order, hash: digest(body) });
  }
  return pages;
}

export class ReviewConflict extends Error {
  constructor() {
    super('正文或审阅记录有更新，请刷新清单后再保存。');
  }
}

// The page and Markdown must agree on both ordering and stale approvals.
function buildReview(pages, previous, changes = []) {
  const boundary = previous.indexOf(NOTES);
  if (previous && (boundary < 0 || !previous.startsWith('# 知识树审阅清单'))) {
    throw new Error('REVIEW.md 的清单标记缺失，已保留原文件');
  }
  const body = previous.slice(0, boundary);
  const notes = previous ? previous.slice(boundary) : NOTES + '\n\n## 审阅笔记\n';
  const old = new Map();
  for (const line of body.split(/\r?\n/).filter(s => s.startsWith('- [') || s.includes('<!-- kt:'))) {
    const m = line.match(/^- \[([ xX])\] .*<!-- kt:(\S+) (\w+)(?: (\w+))? -->(.*)$/);
    if (!m || old.has(m[2])) throw new Error('请核对审阅行，原文件已保留 ' + line);
    const [, mark, key, hash, prior, note] = m;
    old.set(key, { approved: mark === ' ' ? prior : hash, line, note });
  }

  const bySlug = new Map(pages.map(p => [p.slug, p]));
  if (bySlug.size !== pages.length) throw new Error('审阅清单包含重复网址');
  const updates = new Map(changes.map(change => [change.slug, change]));
  const rows = [], summary = [], entries = [];
  let total = 0, done = 0, changed = 0;
  function emit(page, section = '') {
    const { title, slug, source, hash, status } = page;
    const key = slug || '/';
    const record = old.get(key);
    let approved = record?.approved;
    const note = record?.note ?? '';
    old.delete(key);
    const root = slug.split('/')[0];
    const group = roots.includes(root) ? bySlug.get(root).title : '网站入口';
    const draft = status === 'draft';
    // Only touched rows conflict. Unrelated edits made in another tab survive.
    const version = () => digest(JSON.stringify([title, hash, draft, approved]));
    const state = () => approved === hash ? 'reviewed' : approved ? 'stale' : 'pending';
    const change = updates.get(slug);
    if (change) {
      if (change.hash !== version() || change.from !== state()) throw new ReviewConflict();
      approved = change.checked ? hash : undefined;
      updates.delete(slug);
    }
    const reviewStatus = state();
    entries.push({ slug, title, source, hash: version(), group, section, status: reviewStatus, draft });
    const checked = reviewStatus === 'reviewed';
    const outdated = reviewStatus === 'stale';
    total++;
    if (checked) done++;
    if (outdated) changed++;
    const link = status === 'draft' ? '草稿' : `[预览](http://127.0.0.1:4321${SITE_BASE}/${slug ? slug + '/' : ''})`;
    const badge = outdated ? ' · **旧版已审，待复核**' : '';
    const label = title.replace(/[[\]]/g, '\\$&');
    rows.push(`- [${checked ? 'x' : ' '}] [${label}](${source}) · ${link}${badge} <!-- kt:${key} ${hash}${outdated ? ' ' + approved : ''} -->${note}`);
  }
  function group(slug, depth) {
    const index = bySlug.get(slug);
    rows.push('', '#'.repeat(depth) + ' ' + index.title, '');
    const category = depth > 2 ? index.title : '';
    emit(index, category);
    const children = pages.filter(p => posix.dirname(p.slug) === slug)
      .sort((a, b) => a.order - b.order || a.slug.localeCompare(b.slug));
    const isSection = p => !p.status && /\/index\.mdx?$/.test(p.source);
    for (const child of children.filter(p => !isSection(p))) emit(child, category);
    for (const child of children.filter(isSection)) group(child.slug, depth + 1);
  }
  function section(title, writeRows) {
    const start = { total, done, changed };
    writeRows();
    const anchor = title.toLowerCase().replace(/\s+/g, '-');
    summary.push(`| [${title}](#${anchor}) | ${done - start.done} / ${total - start.total} | ${changed - start.changed} |`);
  }
  const roots = [...DOMAINS.map(d => d.id), 'projects', 'learning-paths'];
  for (const slug of roots) {
    if (bySlug.has(slug)) section(bySlug.get(slug).title, () => group(slug, 2));
  }
  const rest = pages.filter(p => !roots.includes(p.slug.split('/')[0]));
  if (rest.length) section('网站入口', () => {
    rows.push('', '## 网站入口', '');
    for (const p of rest.sort((a, b) => a.slug.localeCompare(b.slug))) emit(p);
  });
  if (updates.size) throw new ReviewConflict();
  if (total !== pages.length) throw new Error('存在缺少分类导读的页面');
  if (old.size) rows.push('', '## 已移出目录', '', ...Array.from(old.values(), item => item.line));
  const text = [
    '# 知识树审阅清单', '',
    `已审 **${done} / ${pages.length}** 页，待复核 ${changed} 页。全站共 ${pages.filter(p => p.status).length} 篇技术文章。`,
    '', `[打开本地审阅网页](http://127.0.0.1:4321${SITE_BASE}/review/) · 勾选后按 **Ctrl+S** 保存。`,
    '', '也可直接将 `[ ]` 改为 `[x]`，运行 `npm run docs:review` 刷新进度。',
    '已审原件有改动时自动标为待复核。请保留行尾标记，个人备注写在文末。', '',
    '| 板块 | 已审 / 总页数 | 待复核 |', '|---|---:|---:|', ...summary, ...rows, '', notes,
  ].join('\n');
  return { entries, text };
}

export function renderReview(pages, previous = '') {
  return buildReview(pages, previous).text;
}

export function localReview({ directory = ROOT, getPages = inventory } = {}, changes) {
  const file = join(directory, 'REVIEW.md');
  const readFile = () => existsSync(file) ? readFileSync(file, 'utf8') : '';
  const before = readFile();
  const result = buildReview(getPages(), before, changes);
  // No changes argument means a read-only request. The CLI passes [] to refresh.
  if (changes && result.text !== before) {
    const temp = file + '.tmp';
    const fd = openSync(temp, 'wx', 0o600);
    try {
      try {
        writeFileSync(fd, result.text);
      } finally {
        closeSync(fd);
      }
      if (readFile() !== before) throw new ReviewConflict();
      renameSync(temp, file);
    } catch (error) {
      rmSync(temp, { force: true });
      throw error;
    }
  }
  return result;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.argv.includes('--if-present') && !existsSync(join(ROOT, 'REVIEW.md'))) process.exit(0);
  const { text } = localReview({}, []);
  console.log('REVIEW.md · ' + text.split('\n')[2]);
}
