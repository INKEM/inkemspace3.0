// The local and production adapters authenticate before invoking this handler.
const json = (data, status = 200, headers = {}) =>
  Response.json(data, { status, headers: { 'Cache-Control': 'no-store', ...headers } })
class Problem extends Error {
  constructor(message, status = 400) {
    super(message)
    this.status = status
  }
}
function check(ok, message, status) {
  if (!ok) throw new Problem(message, status)
}
function field(value, max, optional = false) {
  const s = typeof value === 'string' ? value.trim() : ''
  check((optional || s) && s.length <= max, '请检查必填项和字数。')
  return s
}
function website(value) {
  const raw = field(value, 500, true)
  if (!raw) return ''
  const link = URL.canParse(raw) && new URL(raw)
  check(
    link && ['http:', 'https:'].includes(link.protocol) && !link.username && !link.password,
    '请填写以 https:// 或 http:// 开头的网址。',
  )
  return link.href
}
async function digest(input) {
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(input))
  return btoa(String.fromCharCode(...new Uint8Array(hash)))
}

const visible = `WITH RECURSIVE visible AS (
  SELECT * FROM comments WHERE thread=? AND state='approved' AND parent IS NULL
  UNION ALL
  SELECT c.* FROM comments c JOIN visible v ON c.parent=v.id WHERE c.state='approved'
)`

async function handle(req, env, identity) {
  const url = new URL(req.url)
  const route = url.pathname
  const admin = route.startsWith('/api/admin/')
  if (admin) check(identity.admin, '请进入本地管理后台。', 401)
  const owner = env.ADMIN_EMAIL || 'author@example.invalid'
  const sql = (query, ...args) =>
    args.length ? env.DB.prepare(query).bind(...args) : env.DB.prepare(query)
  const rows = async (...args) => (await sql(...args).all()).results
  const first = (...args) => sql(...args).first()
  const threadById = async (id) => {
    check(typeof id === 'string' && Object.hasOwn(env.PAGES, id), '该页面未开放留言。', 404)
    return first('SELECT * FROM threads WHERE id=?', id)
  }

  if (req.method === 'GET' && route === '/api/comments') {
    const thread = await threadById(url.searchParams.get('thread'))
    const items = await rows(
      visible +
        ' SELECT id,parent,name,website,body,created,author,pinned FROM visible ORDER BY pinned DESC,created DESC,id DESC',
      thread.id,
    )
    return json({ closed: !!thread.closed, items })
  }
  if (req.method === 'GET' && route === '/api/admin/inbox') {
    const [threads, items, mail] = await Promise.all([
      rows('SELECT * FROM threads ORDER BY id'),
      rows(
        'SELECT id,thread,parent,name,email,website,body,created,author,pinned,state,unsubscribe IS NOT NULL AS subscribed FROM comments ORDER BY created DESC,id DESC',
      ),
      env.ADMIN_EMAIL ? [] : rows('SELECT * FROM mailbox ORDER BY id DESC'),
    ])
    return json({ threads: threads.filter((t) => Object.hasOwn(env.PAGES, t.id)), items, mail })
  }
  check(
    req.method === 'POST' && req.headers.get('content-type') === 'application/json',
    '请求格式不正确。',
    405,
  )
  const data = await req.json().catch(() => null)
  check(data && typeof data === 'object', '未收到有效内容。')
  const now = Date.now()
  const mail = (recipient, subject, body, link, token = null) =>
    sql(
      'INSERT INTO mailbox(recipient,subject,body,link,unsubscribe,created) VALUES(?,?,?,?,?,?)',
      recipient,
      subject,
      body,
      link,
      token,
      now,
    )
  if (route === '/api/unsubscribe') {
    await sql(
      'UPDATE comments SET unsubscribe=NULL WHERE unsubscribe=?',
      field(data.token, 80),
    ).run()
    return json({ ok: true })
  }
  if (route === '/api/admin/close') {
    const t = await threadById(data.thread)
    check(typeof data.closed === 'boolean', '请选择留言区状态。')
    await sql('UPDATE threads SET closed=? WHERE id=?', Number(data.closed), t.id).run()
    return json({ ok: true })
  }
  async function notifyReply(item, t) {
    if (!item.parent || item.notified) return
    const p = await first(visible + ' SELECT * FROM visible WHERE id=?', t.id, item.parent)
    if (!p?.unsubscribe || item.email === p.email) return
    // A restored or re-approved reply must not notify the reader twice.
    await env.DB.batch([
      sql(
        `INSERT INTO mailbox(recipient,subject,body,link,unsubscribe,created)
        SELECT ?,?,?,?,?,? FROM comments WHERE id=? AND state='approved' AND notified=0`,
        p.email,
        '《' + t.title + '》有了新回复',
        item.name + ' 回复了你的留言「' + p.body.slice(0, 60) + '」\n\n' + item.body,
        t.path + '#comment-' + item.id,
        p.unsubscribe,
        now,
        item.id,
      ),
      sql('UPDATE comments SET notified=1 WHERE id=?', item.id),
    ])
  }
  if (route === '/api/admin/moderate') {
    check(Number.isSafeInteger(data.id), '请选择一条留言。')
    const item = await first('SELECT * FROM comments WHERE id=?', data.id)
    check(item, '找不到这条留言。', 404)
    const t = await threadById(item.thread)
    if (data.action === 'pin' || data.action === 'unpin') {
      check(!item.parent && item.state === 'approved', '仅能置顶已公开的主留言。')
      await sql(
        'UPDATE comments SET pinned=? WHERE id=?',
        Number(data.action === 'pin'),
        item.id,
      ).run()
    } else {
      check(
        ['approved', 'hidden', 'spam', 'trash', 'pending'].includes(data.action),
        '未知审核操作。',
      )
      if (data.action === 'approved' && item.parent)
        check(
          await first(visible + ' SELECT id FROM visible WHERE id=?', t.id, item.parent),
          '请先公开被回复的留言。',
        )
      await sql('UPDATE comments SET state=?,pinned=0 WHERE id=?', data.action, item.id).run()
      if (data.action === 'approved')
        await notifyReply(item, t).catch(() =>
          console.error('reply notification could not be queued'),
        )
    }
    return json({ ok: true })
  }

  check(route === '/api/comments' || route === '/api/admin/reply', '没有这个接口。', 404)
  const t = await threadById(data.thread)
  check(!t.closed, '这里已暂停新留言。', 409)
  check(!data.company, '无法提交，请稍后重试。')
  const body = field(data.body, 3000)
  const parent = data.parent ?? null
  if (parent !== null || admin) {
    check(
      Number.isSafeInteger(parent) &&
        (await first(visible + ' SELECT id FROM visible WHERE id=?', t.id, parent)),
      '原留言暂不可回复。',
      409,
    )
  }
  const name = admin ? '一杯为品' : field(data.name, 32)
  const email = admin ? owner : field(data.email, 254).toLowerCase()
  const site = admin ? '' : website(data.website)
  check(/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email), '请检查邮箱地址。')
  let browser = null,
    approved = admin
  const headers = {}
  if (!admin) {
    check(email !== owner, '请使用其他邮箱。')
    check(
      !['一杯为品', '博主', '站长', '管理员'].includes(
        name.normalize('NFKC').replace(/[\s\p{Cf}]/gu, ''),
      ),
      '这是保留署名，请换一个昵称。',
    )
    const cookie =
      req.headers.get('cookie')?.match(/(?:^|;\s*)ink_reader=([a-f0-9-]{36})(?:;|$)/)?.[1] ||
      crypto.randomUUID()
    browser = await digest(cookie)
    headers['Set-Cookie'] =
      'ink_reader=' +
      cookie +
      '; Path=/api; HttpOnly; SameSite=Strict; Max-Age=7776000' +
      (env.SERVICE ? '; Secure' : '')
    const client = await digest(identity.client)
    await sql('DELETE FROM limits_log WHERE created<?', now - 60000).run()
    const rate = await sql(
      'INSERT INTO limits_log SELECT ?,? WHERE (SELECT COUNT(*) FROM limits_log WHERE client=?)<8',
      client,
      now,
      client,
    ).run()
    check(rate.meta.changes, '发得有点快，请一分钟后再试。', 429)
    approved = !!(await first(
      "SELECT id FROM comments WHERE browser=? AND name=? AND email=? AND state='approved' LIMIT 1",
      browser,
      name,
      email,
    ))
    if ((body.match(/https?:\/\//gi) || []).length > 2) approved = false
  }
  const state = approved ? 'approved' : 'pending'
  const item = await first(
    `INSERT INTO comments(thread,parent,name,email,website,body,author,state,created,browser,unsubscribe)
    SELECT ?,?,?,?,?,?,?,?,?,?,? WHERE NOT EXISTS
    (SELECT 1 FROM comments WHERE thread=? AND parent IS ? AND email=? AND body=? AND created>?)
    RETURNING *`,
    t.id,
    parent,
    name,
    email,
    site,
    body,
    Number(admin),
    state,
    now,
    browser,
    !admin && data.notify === true ? crypto.randomUUID() : null,
    t.id,
    parent,
    email,
    body,
    now - 300000,
  )
  check(item, '这条留言已经提交过了。', 409)
  try {
    if (!admin)
      await mail(
        owner,
        (approved ? '新留言' : '待审核') + ' · ' + t.title,
        name + ' 写道\n\n' + body,
        (env.SERVICE ? '/admin#review-' : '/local/admin/#review-') + item.id,
      ).run()
    if (approved) await notifyReply(item, t)
  } catch {
    console.error('comment notification could not be queued')
  }
  return json({ id: item.id, state }, 201, headers)
}

export async function commentAPI(req, env, identity) {
  try {
    return await handle(req, env, identity)
  } catch (e) {
    if (e instanceof Problem) return json({ error: e.message }, e.status)
    console.error('comment request failed')
    return json({ error: '留言服务暂时不可用，请稍后重试。' }, 500)
  }
}

export default {
  async fetch(req, env) {
    if (!env.LOCAL_KEY || req.headers.get('x-preview-key') !== env.LOCAL_KEY)
      return json({ error: '未开放' }, 403)
    return commentAPI(req, env, {
      admin: req.headers.get('x-admin') === '1',
      client: env.LOCAL_KEY + req.headers.get('x-client'),
    })
  },
}
