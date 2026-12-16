import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { DatabaseSync } from 'node:sqlite'
import worker, { pageKey } from '../index.js'

function fixture() {
  const db = new DatabaseSync(':memory:')
  const schema = readFileSync(new URL('../schema.sql', import.meta.url), 'utf8')
  db.exec(schema)
  const env = {
    DB: {
      prepare: (sql) => ({ sql, bind: (...params) => ({ sql, params }) }),
      batch(statements) {
        db.exec('BEGIN')
        try {
          const results = statements.map(({ sql, params = [] }) => ({
            results: db.prepare(sql).all(...params),
          }))
          db.exec('COMMIT')
          return results
        } catch (e) {
          db.exec('ROLLBACK')
          throw e
        }
      },
    },
    LIMIT: { limit: async () => ({ success: true }) },
  }
  const hit = (visitor = null, page = null, headers = {}) => {
    const body = JSON.stringify({ visitor, page })
    const origin = 'https://www.inkem.space'
    return worker.fetch(
      new Request(origin + '/api/visits', {
        method: 'POST',
        body,
        headers: {
          Origin: origin,
          'Content-Type': 'application/json',
          'Content-Length': String(Buffer.byteLength(body)),
          'CF-Connecting-IP': '192.0.2.7',
          ...headers,
        },
      }),
      env,
    )
  }
  return { db, hit, env, schema }
}

test('one visitor, repeated visits, independent pages and unavailable storage', async () => {
  const { db, hit, schema } = fixture()
  const first = crypto.randomUUID()
  assert.deepEqual(await (await hit(first)).json(), { visitors: 1, views: 1, pageViews: null })
  assert.deepEqual(await (await hit(first, '/posts/中文/')).json(), {
    visitors: 1,
    views: 2,
    pageViews: 1,
  })
  db.exec(schema)
  assert.deepEqual(await (await hit(first, '/posts/%E4%B8%AD%E6%96%87')).json(), {
    visitors: 1,
    views: 3,
    pageViews: 2,
  })
  assert.deepEqual(await (await hit(crypto.randomUUID(), '/notes/7/')).json(), {
    visitors: 2,
    views: 4,
    pageViews: 1,
  })
  assert.deepEqual(await (await hit(null, '/notes/7/')).json(), {
    visitors: 2,
    views: 5,
    pageViews: 2,
  })
  assert.equal(db.prepare('SELECT COUNT(*) n FROM visitors').get().n, 2)
  assert.equal(db.prepare('SELECT COUNT(*) n FROM visitors WHERE digest=?').get(first).n, 0)
  db.close()
})

test('malformed input, non-site traffic, opt-outs, bots and throttling do not write', async () => {
  const { db, hit, env } = fixture()
  for (const path of [
    '/notes/../admin',
    '/notes/%',
    '/admin',
    '/notes/test?user=A',
    '/notes/a#b',
    '/notes/%00',
    '/notes/',
    '/notes//x',
  ]) {
    assert.equal(pageKey(path), null)
    assert.equal((await hit(null, path)).status, 400)
  }
  assert.equal((await hit('invalid')).status, 400)
  for (const [key, value, status] of [
    ['Origin', 'https://example.org', 403],
    ['Sec-Fetch-Site', 'cross-site', 403],
    ['DNT', '1', 204],
    ['Sec-GPC', '1', 204],
    ['User-Agent', 'crawler', 204],
    ['Content-Length', '3000', 413],
    ['Content-Type', 'text/plain', 415],
  ]) {
    assert.equal((await hit(null, null, { [key]: value })).status, status)
  }
  env.LIMIT.limit = async () => ({ success: false })
  assert.equal((await hit()).status, 429)
  assert.equal(db.prepare('SELECT views FROM totals').get().views, 0)
  db.close()
})

test('failure rolls back visitor and totals together, returns no database error text', async () => {
  const { db, hit } = fixture()
  db.exec('DROP TABLE pages')
  const response = await hit(crypto.randomUUID(), '/lanshan/poem/')
  assert.equal(response.status, 503)
  assert.equal(await response.text(), '')
  assert.equal(db.prepare('SELECT COUNT(*) n FROM visitors').get().n, 0)
  assert.equal(db.prepare('SELECT views FROM totals').get().views, 0)
  db.close()
})
