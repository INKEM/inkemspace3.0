const escape = (s) =>
  s.replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
export function content(env, m) {
  const reader = !!m.unsubscribe
  const href = (reader ? env.BLOG : env.SERVICE) + m.link
  const cancel = reader ? env.SERVICE + '/unsubscribe#' + encodeURIComponent(m.unsubscribe) : ''
  const action = reader ? '查看回复' : '管理留言'
  const html =
    '<div style="max-width:580px;padding:34px;margin:auto;background:#fcfaf5;color:#201e19;font:16px/1.9 serif">' +
    '<strong style="font-size:20px;color:#b72e1b">一杯为品</strong><h2>' +
    escape(m.subject) +
    '</h2><p>' +
    escape(m.body).replaceAll('\n', '<br>') +
    '</p>' +
    '<a style="color:#b72e1b" href="' +
    escape(href) +
    '">' +
    action +
    ' →</a>' +
    (reader
      ? '<p><a style="color:#706b61" href="' + escape(cancel) + '">取消这条留言的提醒</a></p>'
      : '') +
    '</div>'
  return {
    from: env.FROM,
    to: [m.recipient],
    subject: m.subject,
    html,
    text: m.body + '\n\n' + action + ' ' + href + (reader ? '\n取消这条留言的提醒 ' + cancel : ''),
  }
}

export async function deliver(env) {
  if (!env.RESEND_API_KEY) return
  const now = Date.now()
  const db = env.DB
  const { results } = await db
    .prepare(
      `SELECT m.* FROM mailbox m LEFT JOIN deliveries d ON d.mail_id=m.id
 WHERE d.sent IS NULL AND coalesce(d.attempts,0)<5 AND coalesce(d.attempted,0)<? AND m.created>?
 ORDER BY m.id LIMIT 2`,
    )
    .bind(now - 300000, now - 23 * 3600000)
    .all()
  for (const m of results) {
    if (
      m.unsubscribe &&
      !(await db
        .prepare("SELECT id FROM comments WHERE unsubscribe=? AND state='approved'")
        .bind(m.unsubscribe)
        .first())
    ) {
      await db.prepare('DELETE FROM mailbox WHERE id=?').bind(m.id).run()
      continue
    }
    const claim = await db
      .prepare(
        `INSERT INTO deliveries(mail_id,attempted,attempts)
   SELECT ?,?,1 WHERE (SELECT COUNT(*) FROM deliveries WHERE attempted>?)<90
   ON CONFLICT(mail_id) DO UPDATE SET attempted=excluded.attempted,attempts=attempts+1 WHERE sent IS NULL AND attempted<?`,
      )
      .bind(m.id, now, now - 86400000, now - 300000)
      .run()
    if (!claim.meta.changes) continue
    try {
      const result = await fetch('https://api.resend.com/emails', {
        method: 'POST',
        headers: {
          Authorization: 'Bearer ' + env.RESEND_API_KEY,
          'Content-Type': 'application/json',
          'Idempotency-Key': 'inkem-comment-' + m.id + '-' + m.created,
        },
        body: JSON.stringify(content(env, m)),
        signal: AbortSignal.timeout(12000),
      })
      if (!result.ok) {
        console.warn('Mail provider status', result.status)
        continue
      }
      await db.prepare('UPDATE deliveries SET sent=? WHERE mail_id=?').bind(Date.now(), m.id).run()
    } catch {
      console.error('Mail delivery deferred')
    }
  }
}
