import { useEffect, useRef, useState } from 'react';

const base = import.meta.env.BASE_URL.replace(/\/$/, '') + '/';
const statuses = { all: '全部', pending: '未审', stale: '待复核', reviewed: '已审' };
type Filter = keyof typeof statuses;
type Entry = {
  slug: string; title: string; group: string; section: string; source: string;
  status: Exclude<Filter, 'all'>; hash: string; draft: boolean;
};
type Change = { slug: string; hash: string; from: Entry['status']; checked: boolean };
type Edits = Map<string, boolean>;

async function request(changes?: Change[]): Promise<Entry[]> {
  const response = await fetch(base + '__review', changes ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ changes }),
  } : { cache: 'no-store' });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result.entries;
}

function message(error: unknown) {
  return error instanceof Error && !(error instanceof TypeError || error instanceof SyntaxError)
    ? error.message : '无法连接本地知识树，请检查开发服务后重试。';
}

function sections(entries: Entry[]) {
  const groups = new Map<string, Entry[]>();
  for (const entry of entries) {
    if (!groups.has(entry.group)) groups.set(entry.group, []);
    groups.get(entry.group)!.push(entry);
  }
  return groups;
}

export default function ReviewList() {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [history, setHistory] = useState<Edits[]>([]);
  const [group, setGroup] = useState('');
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<Filter>('all');
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState('');
  const inFlight = useRef(false);

  const edits = history.at(-1) ?? new Map<string, boolean>();
  const checked = (row: Entry) => edits.get(row.slug) ?? (row.status === 'reviewed');
  const done = (rows: Entry[]) => rows.filter(checked).length;
  const groups = sections(entries);
  const count = done(entries);
  const needle = query.trim().toLowerCase();
  const matches = entries.filter(row => (!group || group === row.group) &&
    [row.title, row.section, row.source.slice(row.source.lastIndexOf('/') + 1)]
      .some(field => field.toLowerCase().includes(needle)));
  const current = (row: Entry) => checked(row) ? 'reviewed' : row.status === 'stale' ? 'stale' : 'pending';
  const subset = (value: Filter) => matches.filter(row => value === 'all' || current(row) === value);
  const visible = sections(subset(filter));

  async function sync(changes?: Change[]) {
    if (inFlight.current) return;
    inFlight.current = true;
    setSaving(!!changes);
    setError('');
    try {
      const next = await request(changes);
      setEntries(next);
      setHistory([]);
      setSaved(!!changes);
      setReady(true);
    } catch (e) {
      setError(message(e));
    } finally {
      setSaving(false);
      inFlight.current = false;
    }
  }

  useEffect(() => {
    const params = new URLSearchParams(location.search);
    const status = params.get('status') as Filter;
    if (Object.hasOwn(statuses, status)) setFilter(status);
    setQuery(params.get('q') || '');
    setGroup(params.get('group') || '');
    void sync();
  }, []);

  useEffect(() => {
    if (!ready) return;
    const url = new URL(location.href);
    for (const [key, value] of Object.entries({ group, q: query, status: filter === 'all' ? '' : filter })) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    window.history.replaceState(null, '', url);
  }, [group, query, filter, ready]);

  function edit(rows: Entry[], value: boolean) {
    if (inFlight.current) return;
    const next = new Map(edits);
    for (const row of rows) {
      if (value === (row.status === 'reviewed')) next.delete(row.slug);
      else next.set(row.slug, value);
    }
    setSaved(false);
    setHistory(previous => [...previous, next]);
  }

  function save() {
    if (!edits.size) return;
    const changes = entries.filter(row => edits.has(row.slug)).map(row => ({
      slug: row.slug, hash: row.hash, from: row.status, checked: checked(row),
    }));
    void sync(changes);
  }

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === 's') {
        event.preventDefault();
        if (!event.repeat) save();
      }
    }
    function warn(event: BeforeUnloadEvent) {
      event.preventDefault();
      event.returnValue = true;
    }
    window.addEventListener('keydown', shortcut);
    if (edits.size) window.addEventListener('beforeunload', warn);
    return () => {
      window.removeEventListener('keydown', shortcut);
      window.removeEventListener('beforeunload', warn);
    };
  });

  function choose(name: string) {
    setGroup(name);
    window.scrollTo(0, 0);
  }

  const feedback = saving ? '正在保存…' : edits.size ? `${edits.size} 项未保存`
    : saved ? '已保存到本机' : '仅保存在本机';

  return <div className="review">
    <a className="skip" href="#list">跳到审阅清单</a>
    <aside>
      <a className="brand" href={base} target="_blank" rel="noopener">知识树 <Arrow /></a>
      <div className="progress">
        <span>审阅进度</span>
        <strong>{count}<small> / {entries.length}</small></strong>
        <progress aria-label="审阅进度" value={count} max={entries.length || 1} />
      </div>
      <nav aria-label="按板块筛选">
        {([['', entries], ...groups] as [string, Entry[]][]).map(([name, rows]) =>
          <button key={name} disabled={!ready} aria-pressed={name === group} onClick={() => choose(name)}>
            {name || '全部板块'}<small>{done(rows)} / {rows.length}</small>
          </button>)}
      </nav>
    </aside>

    <main id="list">
      <header>
        <div className="actions">
          <h1>审阅清单</h1>
          <span role="status" className={edits.size ? 'changed' : ''}>{feedback}</span>
          <button className="undo" disabled={!history.length || saving}
            onClick={() => setHistory(previous => previous.slice(0, -1))}>撤销</button>
          <button className="save" aria-keyshortcuts="Control+S Meta+S" disabled={!edits.size || saving}
            onClick={save}>保存 <kbd>Ctrl+S</kbd></button>
        </div>
        {error && <div className="error" role="alert">{error}
          <button onClick={() => {
            if (!edits.size || confirm('放弃未保存的勾选并重新读取本地清单？')) void sync();
          }}>重新读取</button>
        </div>}
      </header>

      <div className="tools">
        <select aria-label="按板块筛选" disabled={!ready} value={group} onChange={e => choose(e.target.value)}>
          <option value="">全部板块</option>
          {[...groups.keys()].map(name => <option value={name} key={name}>{name}</option>)}
        </select>
        <label className="search">
          <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden="true">
            <circle cx="8" cy="8" r="6"/><path d="m12.5 12.5 5 5"/>
          </svg>
          <input type="search" disabled={!ready} aria-label="搜索章节或文件名" placeholder="搜索章节或文件名…" value={query}
            onChange={e => setQuery(e.target.value)} />
        </label>
        <div className="states" role="group" aria-label="按审阅状态筛选">
          {(Object.keys(statuses) as Filter[]).map(status =>
            <button key={status} disabled={!ready} aria-pressed={status === filter} onClick={() => setFilter(status)}>
              {statuses[status]} <small>{subset(status).length}</small>
            </button>)}
        </div>
      </div>

      {!ready && !error && <p role="status">正在读取本地清单…</p>}
      {ready && visible.size === 0 && <div className="empty">
        <p role="status">没有符合条件的页面。</p>
        <button onClick={() => { choose(''); setQuery(''); setFilter('all'); }}>清除筛选</button>
      </div>}
      {[...visible].map(([name, rows]) => {
        const allChecked = rows.every(checked);
        const limited = needle || filter !== 'all';
        return <section key={name}>
          <div className="group">
            <h2>{name}</h2><small>{done(rows)} / {rows.length}</small>
            {rows.length > 1 && <button disabled={saving} onClick={() => edit(rows, !allChecked)}>
              {allChecked ? '取消全选' : limited ? '全选结果' : '本章全选'}
            </button>}
          </div>
          <ul>
            {rows.map(row => {
              const index = /\/index\.mdx?$/.test(row.source);
              return <li key={row.slug} className={index ? 'index' : ''}>
                <label>
                  <input type="checkbox" checked={checked(row)} aria-disabled={saving}
                    onChange={event => edit([row], event.target.checked)} />
                  <span>{row.title}</span>
                  {row.status === 'stale' && !checked(row) && <b>待复核</b>}
                  {index ? <small>导读</small> : <small>{row.section}</small>}
                </label>
                {row.draft ? <small>草稿</small> :
                  <a href={base + (row.slug ? row.slug + '/' : '')} target="_blank" rel="noopener"
                    aria-label={`阅读《${row.title}》，在新标签页打开`}>阅读 <Arrow /></a>}
              </li>;
            })}
          </ul>
        </section>;
      })}
    </main>
  </div>;
}

function Arrow() {
  return <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M3 13 13 3M4 3h9v9"/>
  </svg>;
}
