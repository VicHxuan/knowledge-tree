import { SITE_BASE } from './lib/docs-model.mjs';
import { localReview, ReviewConflict } from './local-review.mjs';

const MAX_BYTES = 128 * 1024;
const peers = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1']);

function sameMachine(req) {
  const { host, origin, 'sec-fetch-site': site } = req.headers;
  if (!peers.has(req.socket.remoteAddress) || !/^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$/i.test(host)) return false;
  if (site && site !== 'same-origin' && site !== 'none') return false;
  const expected = (req.socket.encrypted ? 'https://' : 'http://') + host;
  return origin === expected || (origin === undefined && req.method === 'GET');
}

function validPatch(payload) {
  if (!Array.isArray(payload?.changes) || !payload.changes.length || Object.keys(payload).length !== 1) return false;
  const seen = new Set();
  for (const row of payload.changes) {
    if (!row || typeof row.slug !== 'string' || seen.has(row.slug) || Object.keys(row).length !== 4 ||
        typeof row.hash !== 'string' || !/^[0-9a-f]{16}$/.test(row.hash) ||
        typeof row.checked !== 'boolean' || !['pending', 'stale', 'reviewed'].includes(row.from)) return false;
    seen.add(row.slug);
  }
  return true;
}

// Install only on the dev server. The browser sends checkbox deltas, never paths or Markdown.
export function reviewApi(options) {
  return async (req, res, next) => {
    // Astro rewrites req.url after Connect has recorded the original base path.
    if ((req.originalUrl ?? req.url)?.split('?')[0] !== SITE_BASE + '/__review') return next();
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    const reply = (code, data) => {
      res.statusCode = code;
      res.end(JSON.stringify(data));
    };
    if (!sameMachine(req)) return reply(403, { error: '请通过本机知识树打开审阅页。' });
    if (req.method !== 'GET' && req.method !== 'POST') {
      res.setHeader('Allow', 'GET, POST');
      return reply(405, { error: '请求方式无效。' });
    }

    let changes;
    if (req.method === 'POST') {
      if (req.headers['content-type']?.split(';')[0].trim().toLowerCase() !== 'application/json') {
        return reply(415, { error: '保存请求需要 JSON 格式。' });
      }
      try {
        const chunks = [];
        let size = 0;
        for await (const chunk of req.iterator({ destroyOnReturn: false })) {
          size += chunk.length;
          if (size > MAX_BYTES) {
            req.resume();
            return reply(413, { error: '一次提交的条目过多，请分批保存。' });
          }
          chunks.push(chunk);
        }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (!validPatch(body)) return reply(400, { error: '审阅条目格式无效。' });
        changes = body.changes;
      } catch {
        return reply(400, { error: '无法读取保存请求。' });
      }
    }

    try {
      const { entries } = localReview(options, changes);
      return reply(200, { entries });
    } catch (error) {
      if (error instanceof ReviewConflict) return reply(409, { error: error.message });
      if (error.code === 'EEXIST') return reply(409, { error: '审阅清单正在写入，请稍后重试。' });
      return reply(500, { error: '请检查本地 REVIEW.md 的格式和读写权限。' });
    }
  };
}
