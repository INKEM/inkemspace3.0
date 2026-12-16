const cookieName = '__Host-ink-admin'
const ttl = 12 * 3600
const response = (data, status = 200, cookie) =>
  Response.json(data, {
    status,
    headers: {
      'Cache-Control': 'private, no-store',
      ...(cookie !== undefined
        ? {
            'Set-Cookie':
              cookieName +
              '=' +
              cookie +
              '; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age=' +
              (cookie ? ttl : 0),
          }
        : {}),
    },
  })
async function hash(value) {
  const array = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return btoa(String.fromCharCode(...new Uint8Array(array)))
}
async function sessionHash(req) {
  const value = req.headers
    .get('cookie')
    ?.match(/(?:^|;\s*)__Host-ink-admin=([a-f0-9-]{36})(?:;|$)/)?.[1]
  return value ? hash(value) : null
}
export async function authenticated(req, env) {
  const key = await sessionHash(req)
  return (
    !!key &&
    !!(await env.DB.prepare('SELECT 1 FROM admin_sessions WHERE digest=? AND expires>?')
      .bind(key, Date.now())
      .first())
  )
}
export async function session(req, env) {
  const data = await req.json().catch(() => null)
  const now = Date.now()
  if (data?.login === false) {
    const key = await sessionHash(req)
    if (key) await env.DB.prepare('DELETE FROM admin_sessions WHERE digest=?').bind(key).run()
    return response({}, 200, '')
  }
  if (data?.step === 'send') {
    if (typeof data.email !== 'string' || data.email.trim().toLowerCase() !== env.ADMIN_EMAIL)
      return response({ error: '请使用管理员邮箱。' }, 400)
    const id = crypto.randomUUID()
    const code = Array.from(crypto.getRandomValues(new Uint8Array(4)), (n) =>
      n.toString(16).padStart(2, '0'),
    )
      .join('')
      .toUpperCase()
    const proof = await hash(env.RATE_SECRET + id + code)
    const limit = await env.DB.prepare(
      `INSERT INTO login_challenges(id,proof,issued)
   SELECT ?,?,? WHERE NOT EXISTS(SELECT 1 FROM login_challenges WHERE issued>?)
   AND (SELECT COUNT(*) FROM login_challenges WHERE issued>?)<5
   AND (SELECT COUNT(*) FROM login_challenges WHERE issued>?)<8`,
    )
      .bind(id, proof, now, now - 60000, now - 3600000, now - 86400000)
      .run()
    if (!limit.meta.changes)
      return response(
        { error: '发送过于频繁。每分钟可申请一次，每小时最多五次，每天最多八次。' },
        429,
      )
    const result = await fetch('https://api.resend.com/emails', {
      method: 'POST',
      headers: {
        Authorization: 'Bearer ' + env.RESEND_API_KEY,
        'Content-Type': 'application/json',
        'Idempotency-Key': 'inkem-login-' + id,
      },
      body: JSON.stringify({
        from: env.FROM,
        to: [env.ADMIN_EMAIL],
        subject: '一杯为品 · 留言管理登录验证',
        text:
          '登录验证码为 ' +
          code +
          '，10 分钟内有效。请在发起登录的页面输入，切勿转发。如非本人操作请忽略。',
      }),
      signal: AbortSignal.timeout(10000),
    }).catch(() => null)
    if (!result?.ok) return response({ error: '邮件暂时无法送出，请稍后重试。' }, 503)
    return response({ id })
  }
  const { id, code } = data || {}
  if (!/^[a-f0-9-]{36}$/.test(id) || typeof code !== 'string' || !/^[0-9a-f]{8}$/i.test(code))
    return response({ error: '请输入邮件中的八位验证码。' }, 400)
  const proof = await hash(env.RATE_SECRET + id + code.toUpperCase())
  const attempt = await env.DB.prepare(
    `UPDATE login_challenges SET attempts=attempts+1,used=(proof=?)
   WHERE id=? AND used=0 AND attempts<5 AND issued>? RETURNING used`,
  )
    .bind(proof, id, now - 600000)
    .first()
  if (!attempt?.used) return response({ error: '验证码不正确或已失效。' }, 400)
  const token = crypto.randomUUID()
  await env.DB.prepare('INSERT INTO admin_sessions(digest,expires) VALUES(?,?)')
    .bind(await hash(token), now + ttl * 1000)
    .run()
  return response({ ok: true }, 200, token)
}
