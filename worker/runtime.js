import { Miniflare } from 'miniflare'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { randomUUID } from 'node:crypto'

export async function runtime(pages, persist = false) {
  const key = randomUUID()
  const mf = new Miniflare({
    modules: true,
    scriptPath: fileURLToPath(new URL('./src/index.js', import.meta.url)),
    compatibilityDate: '2025-06-01',
    host: '127.0.0.1',
    d1Databases: ['DB'],
    d1Persist: persist,
    bindings: { LOCAL_KEY: key, PAGES: pages },
    outboundService: () => new Response(null, { status: 403 }),
  })
  const db = await mf.getD1Database('DB')
  const schema = await readFile(new URL('./migrations/001.sql', import.meta.url), 'utf8')
  await db.batch(
    schema
      .split(';')
      .filter((s) => s.trim())
      .map((s) => db.prepare(s)),
  )
  await db.batch(
    Object.entries(pages).map(([id, { title, path }]) =>
      db
        .prepare(
          'INSERT INTO threads(id,title,path) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,path=excluded.path',
        )
        .bind(id, title, path),
    ),
  )
  return {
    db,
    dispose: () => mf.dispose(),
    request(path, { admin = false, cookie = '', client = 'local', body } = {}) {
      const headers = {
        'x-preview-key': key,
        'x-client': client,
        'x-admin': admin ? '1' : '0',
        cookie,
        'content-type': 'application/json',
      }
      return mf.dispatchFetch('http://localhost' + path, {
        headers,
        method: body === undefined ? 'GET' : 'POST',
        body: body === undefined ? undefined : JSON.stringify(body),
      })
    },
  }
}
