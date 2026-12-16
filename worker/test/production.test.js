import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Miniflare } from 'miniflare'
import { build } from 'esbuild'
import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

test('生产适配层隔离验证：后台鉴权、单次验证码、审核、邮件与退出', async (t) => {
  const { outputFiles } = await build({
    entryPoints: [fileURLToPath(new URL('../src/production.js', import.meta.url))],
    bundle: true,
    write: false,
    format: 'esm',
    plugins: [
      {
        name: 'test-pages',
        setup(b) {
          b.onResolve({ filter: /generated\/bundle\.js$/ }, () => ({
            path: 'bundle.js',
            namespace: 'fixture',
          }))
          b.onLoad({ filter: /.*/, namespace: 'fixture' }, () => ({
            contents: 'export const pages={one:{}},template="<body>test</body>"',
          }))
        },
      },
    ],
  })
  const service = 'https://comments.example.org',
    blog = 'https://www.example.org',
    mail = []
  const mf = new Miniflare({
    modules: true,
    script: outputFiles[0].text,
    compatibilityDate: '2026-03-01',
    host: '127.0.0.1',
    d1Databases: ['DB'],
    bindings: {
      SERVICE: service,
      BLOG: blog,
      ADMIN_EMAIL: 'owner@example.org',
      FROM: 'blog@example.org',
      RESEND_API_KEY: 'stub',
      RATE_SECRET: 'stub',
    },
    ratelimits: { LIMIT: { namespace_id: '1', simple: { limit: 50, period: 60 } } },
    outboundService: async (req) => {
      assert.equal(req.url, 'https://api.resend.com/emails')
      mail.push(await req.json())
      return Response.json({ ok: true })
    },
  })
  t.after(() => mf.dispose())
  const db = await mf.getD1Database('DB')
  for (const f of ['001', '002', '003']) {
    const schema = await readFile(new URL('../migrations/' + f + '.sql', import.meta.url), 'utf8')
    await db.batch(
      schema
        .split(';')
        .filter((s) => s.trim())
        .map((s) => db.prepare(s)),
    )
  }
  await db.prepare("INSERT INTO threads(id,title,path) VALUES('one','测试','/one/')").run()
  let cookie = ''
  async function call(path, body, status = 200, origin = service) {
    const res = await mf.dispatchFetch(service + path, {
      method: body ? 'POST' : 'GET',
      headers: { origin, cookie, 'content-type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    })
    const text = await res.text()
    assert.equal(res.status, status, path + ' ' + text.slice(0, 100))
    if (path.startsWith('/api/') && origin === blog)
      assert.equal(res.headers.get('Access-Control-Allow-Origin'), blog)
    if (res.headers.get('set-cookie')?.startsWith('__Host-'))
      cookie = res.headers.get('set-cookie').split(';')[0]
    return JSON.parse(text)
  }
  const session = '/admin/api/admin/session',
    inbox = '/admin/api/admin/inbox'
  await call(inbox, null, 401)
  await call(session, { login: true }, 400)
  await call(session, { step: 'send', email: 'other@example.org' }, 400)
  await call(session, { step: 'send', email: 'owner@example.org' }, 403, blog)
  const { id } = await call(session, { step: 'send', email: 'owner@example.org' })
  const code = mail[0].text.match(/[A-F0-9]{8}/)[0]
  assert.deepEqual(mail[0].to, ['owner@example.org'])
  await call(session, { id, code: code === 'FFFFFFFF' ? '00000000' : 'FFFFFFFF' }, 400)
  await call(session, { id, code })
  const originalCookie = cookie
  assert.ok(cookie.startsWith('__Host-'))
  await call(session, { id, code }, 400)
  await call(
    '/api/comments',
    { thread: 'one', body: '我的留言', name: '小雨', email: 'guest@example.org', notify: true },
    201,
    blog,
  )
  assert.equal((await call(inbox)).items.length, 1)
  await call('/admin/api/admin/moderate', { id: 1, action: 'approved' })
  await call('/admin/api/admin/reply', { thread: 'one', body: '多谢！', parent: 1 }, 201)
  assert.equal((await call('/api/comments?thread=one', null, 200, blog)).items.length, 2)
  await call(session, { login: false })
  cookie = originalCookie
  await call(inbox, null, 401)
  const worker = await mf.getWorker()
  await worker.scheduled()
  assert.ok(mail.some((m) => m.to[0] === 'guest@example.org' && m.html.includes('/unsubscribe#')))
  assert.equal(mail.length, 3)
})
