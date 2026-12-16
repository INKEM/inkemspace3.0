import { createServer } from 'node:http'
import { randomUUID } from 'node:crypto'
import { readPages } from './pages.js'
import { resolve } from 'node:path'
import sirv from 'sirv'
import { runtime } from './runtime.js'
import { seed } from './seed.js'

const port = Number(process.env.COMMENT_PORT || 4397)
const host = '127.0.0.1:' + port
const root = resolve('.comments/site')
const pages = await readPages(root)
const app = await runtime(
  pages,
  process.env.COMMENT_EPHEMERAL === '1' ? false : resolve('.comments/db'),
)
await seed(app.db, pages)
const serve = sirv(root, { dev: true, extensions: ['html'] })
const sessions = new Set()
const server = createServer(async (req, res) => {
  const fail = (status, msg) => {
    res.writeHead(status, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ error: msg }))
  }
  res.setHeader('Cache-Control', 'no-store')
  res.setHeader('X-Frame-Options', 'DENY')
  res.setHeader('Referrer-Policy', 'no-referrer')
  if (req.headers.host !== host || !req.url.startsWith('/') || req.url.startsWith('//'))
    return fail(403, '限本机预览。')
  if (!req.url.startsWith('/api/')) return serve(req, res)
  if (req.headers['sec-fetch-site'] && req.headers['sec-fetch-site'] !== 'same-origin')
    return fail(403, '请从本地预览页面访问。')
  const cookie = req.headers.cookie || ''
  const session = cookie.match(/(?:^|;\s*)ink_admin=([a-f0-9-]{36})(?:;|$)/)?.[1]
  try {
    let body
    if (req.method !== 'GET') {
      if (
        req.method !== 'POST' ||
        req.headers.origin !== 'http://' + host ||
        req.headers['content-type'] !== 'application/json'
      )
        return fail(403, '请从本地预览页面提交。')
      let raw = ''
      req.setEncoding('utf8')
      for await (const chunk of req) {
        raw += chunk
        if (raw.length > 20000) return fail(413, '内容过长。')
      }
      try {
        body = JSON.parse(raw)
      } catch {
        return fail(400, '格式有误。')
      }
      if (req.url === '/api/session') {
        sessions.delete(session)
        const id = body.login === true ? randomUUID() : ''
        if (id) sessions.add(id)
        res.setHeader(
          'Set-Cookie',
          'ink_admin=' + id + '; Path=/api; SameSite=Strict; HttpOnly' + (id ? '' : '; Max-Age=0'),
        )
        res.setHeader('Content-Type', 'application/json')
        return res.end('{}')
      }
    }
    const response = await app.request(req.url, {
      admin: sessions.has(session),
      cookie,
      body,
      client: req.socket.remoteAddress,
    })
    res.writeHead(response.status, {
      'Content-Type': 'application/json',
      ...(response.headers.has('set-cookie')
        ? { 'Set-Cookie': response.headers.get('set-cookie') }
        : {}),
    })
    res.end(await response.text())
  } catch (e) {
    console.error(e.message)
    fail(500, '请检查本地服务。')
  }
})
server.listen(port, '127.0.0.1', () =>
  console.log(
    '本地留言预览 http://' +
      host +
      '/notes/unseen/#comments  管理台 http://' +
      host +
      '/local/admin/  共 ' +
      Object.keys(pages).length +
      ' 个讨论区',
  ),
)
for (const event of ['SIGINT', 'SIGTERM'])
  process.once(event, async () => {
    server.close()
    await app.dispose()
  })
