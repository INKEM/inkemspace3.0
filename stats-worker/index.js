const origin = 'https://www.inkem.space'
const endpoint = '/api/visits'
const uuid = /^[\da-f]{8}-[\da-f]{4}-4[\da-f]{3}-[89ab][\da-f]{3}-[\da-f]{12}$/i
const headers = { 'Cache-Control': 'no-store' }

function empty(status) {
  return new Response(null, { status, headers })
}

// Keep encoded and decoded Chinese slugs, with or without a trailing slash, together.
export function pageKey(path) {
  if (typeof path !== 'string' || path.length > 1500) return null
  try {
    const key = decodeURIComponent(path).normalize('NFC').replace(/\/+$/, '')
    if (!/^\/(notes|posts|lanshan)\/.+/.test(key) || /[?#\\\x00-\x1f]/.test(key)) return null
    if (
      key
        .slice(1)
        .split('/')
        .some((part) => !part || part === '.' || part === '..')
    )
      return null
    return key
  } catch {
    return null
  }
}

async function digest(text) {
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
  return Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, '0')).join('')
}

function totals(db, page) {
  return db
    .prepare(
      'SELECT visitors, views, (SELECT views FROM pages WHERE path = ?) AS pageViews FROM totals WHERE id = 1',
    )
    .bind(page)
}

export async function record(db, visitor, page) {
  const batch = []
  if (visitor) {
    batch.push(
      db.prepare('INSERT OR IGNORE INTO visitors (digest) VALUES (?)').bind(await digest(visitor)),
    )
  }
  batch.push(db.prepare('UPDATE totals SET views = views + 1 WHERE id = 1'))
  if (page) {
    batch.push(
      db
        .prepare(
          'INSERT INTO pages (path, views) VALUES (?, 1) ON CONFLICT(path) DO UPDATE SET views = views + 1',
        )
        .bind(page),
    )
  }
  batch.push(totals(db, page))
  // D1 executes the batch atomically, including the new-visitor trigger.
  return (await db.batch(batch)).at(-1).results[0]
}

// Some edge requests have no Content-Length. Cap the bytes as they arrive.
async function readBody(request) {
  if (!request.body) return null
  const reader = request.body.getReader()
  const bytes = new Uint8Array(2048)
  let length = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (length + value.length > bytes.length) {
      await reader.cancel()
      return null
    }
    bytes.set(value, length)
    length += value.length
  }
  return JSON.parse(new TextDecoder().decode(bytes.subarray(0, length)))
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (url.origin !== origin || url.pathname !== endpoint || url.search) return empty(404)
    const h = request.headers
    if (request.method !== 'POST') return empty(405)
    if (
      h.get('Origin') !== origin ||
      (h.has('Sec-Fetch-Site') && h.get('Sec-Fetch-Site') !== 'same-origin')
    )
      return empty(403)
    if (
      h.get('DNT') === '1' ||
      h.get('Sec-GPC') === '1' ||
      /bot|crawler|spider|headless|preview/i.test(h.get('User-Agent') || '')
    )
      return empty(204)
    if (h.get('Content-Type') !== 'application/json') return empty(415)
    const size = Number(h.get('Content-Length'))
    if (size > 2048) return empty(413)
    const data = await readBody(request).catch(() => null)
    if (!data || typeof data !== 'object') return empty(400)
    const readOnly = data.readOnly === true
    if ('readOnly' in data && !readOnly) return empty(400)
    if (readOnly) {
      // Omit visitor entirely so older Workers reject this request instead of counting a view.
      if ('visitor' in data) return empty(400)
    } else if (
      data.visitor !== null &&
      (typeof data.visitor !== 'string' || !uuid.test(data.visitor))
    ) {
      return empty(400)
    }
    const page = pageKey(data.page)
    if (data.page !== null && !page) return empty(400)
    try {
      // The rate limiter only sees a rotating hash. No address is written to D1.
      const ip = h.get('CF-Connecting-IP')
      if (ip) {
        const key = await digest(Math.floor(Date.now() / 60000) + '/' + ip)
        if (!(await env.LIMIT.limit({ key })).success) return empty(429)
      }
      if (readOnly) {
        const counts = await totals(env.DB, page).first()
        if (page && counts.pageViews === null) counts.pageViews = 0
        return Response.json(counts, { headers })
      }
      const counts = await record(env.DB, data.visitor?.toLowerCase(), page)
      return Response.json(counts, { headers })
    } catch {
      return empty(503)
    }
  },
}
