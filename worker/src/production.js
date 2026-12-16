import { authenticated, session } from './auth.js'
import { pages, template } from '../generated/bundle.js'
import { commentAPI } from './index.js'
import { deliver } from './mail.js'

const deny = (status = 403) =>
  Response.json({ error: '访问受限。' }, { status, headers: { 'Cache-Control': 'no-store' } })
function shell() {
  const nonce = crypto.randomUUID()
  return new Response(template.replace('__NONCE__', nonce), {
    headers: {
      'content-type': 'text/html;charset=utf-8',
      'cache-control': 'private, no-store',
      'referrer-policy': 'no-referrer',
      'x-content-type-options': 'nosniff',
      'content-security-policy':
        "default-src 'none'; base-uri 'none'; script-src 'nonce-" +
        nonce +
        "'; style-src 'unsafe-inline'; connect-src 'self'; img-src https://www.inkem.space; frame-ancestors 'none'; form-action 'none'",
    },
  })
}
function cors(res, origin) {
  const response = new Response(res.body, res)
  response.headers.set('Access-Control-Allow-Origin', origin)
  response.headers.set('Access-Control-Allow-Credentials', 'true')
  response.headers.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
  response.headers.set('Access-Control-Allow-Headers', 'Content-Type')
  response.headers.set('Vary', 'Origin')
  response.headers.set('Cache-Control', 'no-store')
  return response
}
export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url)
    if (url.origin !== env.SERVICE) return deny()
    const origin = request.headers.get('origin')
    const path = url.pathname
    const admin = path === '/admin' || path.startsWith('/admin/')
    if (
      request.method === 'GET' &&
      ['/admin', '/admin/', '/unsubscribe', '/unsubscribe/'].includes(path)
    )
      return shell()
    const publicRoute = path === '/api/comments'
    if (!publicRoute && path !== '/api/unsubscribe' && !path.startsWith('/admin/api/admin/'))
      return deny(404)
    const expected = publicRoute ? env.BLOG : env.SERVICE
    if ((request.method !== 'GET' || origin) && origin !== expected) return deny()
    if (request.method === 'OPTIONS') return cors(new Response(null, { status: 204 }), expected)
    if (!['GET', 'POST'].includes(request.method)) return deny(405)
    const ip = request.headers.get('CF-Connecting-IP') || 'unknown'
    if (request.method === 'POST') {
      if (!env.RATE_SECRET || !env.RESEND_API_KEY) return cors(deny(503), expected)
      if (
        (!admin || path === '/admin/api/admin/session') &&
        !(await env.LIMIT.limit({ key: (admin ? 'auth:' : 'public:') + ip })).success
      )
        return cors(Response.json({ error: '操作过快，请稍后再试。' }, { status: 429 }), expected)
      if (
        request.headers.get('content-type') !== 'application/json' ||
        !request.body ||
        Number(request.headers.get('content-length')) > 20000
      )
        return cors(deny(413), expected)
      const bytes = new Uint8Array(20000)
      let size = 0
      for await (const chunk of request.body) {
        if (size + chunk.length > bytes.length) return cors(deny(413), expected)
        bytes.set(chunk, size)
        size += chunk.length
      }
      request = new Request(url, {
        method: 'POST',
        headers: request.headers,
        body: bytes.subarray(0, size),
      })
    }
    if (admin) {
      if (request.method === 'POST' && path === '/admin/api/admin/session')
        return session(request, env)
      if (!(await authenticated(request, env))) return deny(401)
      url.pathname = path.slice('/admin'.length)
    }
    const res = await commentAPI(
      new Request(url, request),
      { ...env, PAGES: pages },
      { admin, client: env.RATE_SECRET + ip },
    )
    if (res.ok && request.method === 'POST') ctx.waitUntil(deliver(env))
    return publicRoute ? cors(res, expected) : res
  },
  async scheduled(event, env) {
    await deliver(env)
    await env.DB.prepare('DELETE FROM login_challenges WHERE issued<?')
      .bind(Date.now() - 86400000)
      .run()
    await env.DB.prepare('DELETE FROM admin_sessions WHERE expires<?').bind(Date.now()).run()
    await env.DB.prepare('DELETE FROM mailbox WHERE created<?')
      .bind(Date.now() - 7 * 86400000)
      .run()
    await env.DB.prepare('DELETE FROM limits_log WHERE created<?')
      .bind(Date.now() - 60000)
      .run()
  },
}
