import { useEffect, useState, type FormEvent } from 'react'
import { local, siteURL, request, Portrait, Signature, Text, when, type Message } from './shared'
import './admin.css'

const states = {
  pending: '待审核',
  approved: '已公开',
  hidden: '已隐藏',
  spam: '垃圾',
  trash: '回收站',
}
type State = keyof typeof states
type Tab = State | 'all' | 'mail' | 'pages'
type Review = Message & { email: string; state: State; thread: string; subscribed: number }
type Thread = { id: string; title: string; path: string; closed: number }
type Mail = {
  id: number
  recipient: string
  subject: string
  body: string
  link: string
  unsubscribe: string | null
  created: number
}
type Inbox = { threads: Thread[]; items: Review[]; mail: Mail[] }
const tabs: Record<Tab, string> = {
  all: '全部留言',
  ...states,
  pages: '页面设置',
  mail: '模拟信箱',
}
function download(data: Inbox) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify({ threads: data.threads, comments: data.items }, null, 2)], {
      type: 'application/json',
    }),
  )
  const a = document.createElement('a')
  a.href = url
  a.download = 'inkem-comments-' + new Date().toISOString().slice(0, 10) + '.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}

function Login({ onLogin }: { onLogin: () => void }) {
  const [email, setEmail] = useState('')
  const [id, setId] = useState('')
  const [code, setCode] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setMessage('')
    try {
      if (!id) {
        const response = await request<{ id: string }>('admin/session', { step: 'send', email })
        setId(response.id)
        setMessage('验证码已发送，十分钟内有效。')
      } else {
        await request('admin/session', { step: 'verify', code, id })
        onLogin()
      }
    } catch (e) {
      setMessage((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <form className="cm-login" method="post" onSubmit={submit}>
      {id ? (
        <label>
          邮箱验证码
          <input
            className="cm-search"
            required
            autoComplete="one-time-code"
            placeholder="八位数字或字母"
            maxLength={8}
            autoFocus
            value={code}
            onChange={(e) => setCode(e.target.value.trim())}
          />
        </label>
      ) : (
        <label>
          管理员邮箱
          <input
            className="cm-search"
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="请输入邮箱地址"
          />
        </label>
      )}
      <div role="status">{message}</div>
      <div className="cm-actions">
        <button className="cm-primary" disabled={busy}>
          {busy ? '请稍候…' : id ? '登录 →' : '发送验证码 →'}
        </button>
        {id && (
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              setCode('')
              setId('')
              setMessage('')
            }}
          >
            重新申请
          </button>
        )}
        <a href={siteURL}>返回博客</a>
      </div>
    </form>
  )
}
export function Admin() {
  const [inbox, setInbox] = useState<Inbox>()
  const [auth, setAuth] = useState(false)
  const [tab, setTab] = useState<Tab>('all')
  const [text, setText] = useState('')
  const [filter, setFilter] = useState('')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [reply, setReply] = useState(0)
  const [body, setBody] = useState('')
  const [limit, setLimit] = useState(15)
  const [confirming, setConfirming] = useState(0)
  function switchTo(next: Tab) {
    setText('')
    setFilter('')
    setTab(next)
    setLimit(15)
    setReply(0)
    setNote('')
    setConfirming(0)
  }
  function locate(hash: string) {
    switchTo(local && hash === '#mail' ? 'mail' : 'all')
    if (/^#review-\d+$/.test(hash)) {
      setLimit(Infinity)
      requestAnimationFrame(() =>
        document.getElementById(hash.slice(1))?.scrollIntoView({ block: 'center' }),
      )
    }
  }
  async function run(path = '', data?: object, success = '') {
    if (busy) return
    setBusy(true)
    setNote('')
    try {
      if (path) await request(path, data)
      if ((path === 'session' || path === 'admin/session') && !(data as { login: boolean }).login) {
        setInbox(undefined)
        setAuth(true)
        switchTo('all')
        setBody('')
        return
      }
      const fresh = await request<Inbox>('admin/inbox')
      setInbox(fresh)
      setAuth(false)
      if (!inbox) locate(location.hash)
      setNote(success)
      if (path) {
        setReply(0)
        setConfirming(0)
        setBody('')
      }
    } catch (e) {
      const error = (e as Error).message
      if (error === '请进入本地管理后台。' || error === '登录已过期，请刷新页面重新验证。') {
        setAuth(true)
        setInbox(undefined)
      } else setNote(error)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    run()
    const onHash = () => locate(location.hash)
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  useEffect(() => {
    const sync = () => {
      if (inbox && document.visibilityState === 'visible') run()
    }
    document.addEventListener('visibilitychange', sync)
    return () => document.removeEventListener('visibilitychange', sync)
  })
  function session(login: boolean) {
    if (!local) {
      run('admin/session', { login: false })
      return
    }
    run('session', { login })
  }
  if (!inbox)
    return (
      <section className="cm cm-admin cm-gate">
        <h1>留言管理</h1>
        {!local && auth ? (
          <Login onLogin={() => run()} />
        ) : local && auth ? (
          <>
            <div>本机预览使用模拟博主身份。留言保存在本地，通知只进入模拟信箱。</div>
            <button className="cm-primary" disabled={busy} onClick={() => session(true)}>
              以博主身份进入 →
            </button>
          </>
        ) : busy ? (
          '正在打开留言…'
        ) : (
          <button onClick={() => run()}>重试</button>
        )}
        <div role="status">{note}</div>
      </section>
    )
  const { threads, items, mail } = inbox
  const pages = new Map(threads.map((t) => [t.id, t]))
  const messages = new Map(items.map((m) => [m.id, m]))
  function publicItem(m: Review): boolean {
    return m.state === 'approved' && (!m.parent || publicItem(messages.get(m.parent)!))
  }
  const category = (m: Review) => (m.state === 'approved' && !publicItem(m) ? 'hidden' : m.state)
  const matches = (...values: string[]) =>
    values.some((v) => v.toLowerCase().includes(text.trim().toLowerCase()))
  const visible = items.filter(
    (i) =>
      (tab === 'all' || category(i) === tab) &&
      (!filter || filter === i.thread) &&
      matches(i.name, i.email, i.body, pages.get(i.thread)?.title || ''),
  )
  const letters = mail.filter((m) => matches(m.subject, m.recipient, m.body))
  const sections = threads.filter((t) => matches(t.title, t.path, t.id))
  const count = tab === 'pages' ? sections.length : tab === 'mail' ? letters.length : visible.length
  const isReview = tab !== 'pages' && tab !== 'mail'
  function moderate(id: number, action: string) {
    run(
      'admin/moderate',
      { id, action },
      (
        {
          approved: '已公开留言',
          pending: '已移回待审核',
          spam: '已标记为垃圾',
          trash: '已移入回收站',
          hidden: '已隐藏留言',
          pin: '已置顶',
          unpin: '已取消置顶',
        } as Record<string, string>
      )[action],
    )
  }
  function submitReply(e: FormEvent, m: Review) {
    e.preventDefault()
    run('admin/reply', { thread: m.thread, parent: m.id, body }, '已用博主身份回复')
  }
  return (
    <section className="cm cm-admin">
      <div className="cm-admin-head">
        <h1>留言管理</h1>
        <div>
          <a href={siteURL + '/notes/unseen/#comments'} target="_blank" rel="noopener">
            读者视角 ↗
          </a>
          <button onClick={() => run('', undefined, '已刷新')} disabled={busy}>
            刷新
          </button>
          <button onClick={() => session(false)} disabled={busy}>
            退出
          </button>
        </div>
      </div>
      <div className="cm-desk">
        <nav aria-label="留言管理">
          {(Object.keys(tabs) as Tab[])
            .filter((key) => local || key !== 'mail')
            .map((key) => (
              <button key={key} aria-pressed={key === tab} onClick={() => switchTo(key)}>
                {tabs[key]}
                <span>
                  {key === 'mail'
                    ? mail.length
                    : key === 'pages'
                      ? threads.length
                      : key === 'all'
                        ? items.length
                        : items.filter((m) => category(m) === key).length}
                </span>
              </button>
            ))}
          <button onClick={() => download(inbox)} title="含邮箱，导出后请妥善保存">
            导出 JSON ↓
          </button>
          <small>{local ? '仅本地预览，邮件不会对外发送' : '导出包含读者邮箱，请妥善保管。'}</small>
        </nav>
        <div className="cm-board">
          <div className="cm-filters">
            <input
              type="search"
              className="cm-search"
              aria-label="搜索"
              placeholder={
                tab === 'pages'
                  ? '搜索页面标题或网址'
                  : tab === 'mail'
                    ? '搜索邮件或收件人'
                    : '搜索昵称、邮箱或正文'
              }
              value={text}
              onChange={(e) => {
                setNote('')
                setText(e.target.value)
                setLimit(15)
              }}
            />
            {isReview && (
              <select
                aria-label="筛选页面"
                value={filter}
                onChange={(e) => {
                  setNote('')
                  setFilter(e.target.value)
                  setLimit(15)
                }}
              >
                <option value="">全部页面</option>
                {threads.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.title}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div className="cm-feedback" role="status">
            {busy ? '处理中…' : note || tabs[tab] + ' · ' + count}
          </div>
          {!count && (
            <div className="cm-empty">{text || filter ? '没有匹配结果。' : '这里暂时是空的。'}</div>
          )}
          {tab === 'pages'
            ? sections.map((t) => (
                <div key={t.id} className="cm-setting">
                  <div>
                    <a href={siteURL + t.path + '#comments'}>{t.title} ↗</a>
                    <small>{t.id}</small>
                  </div>
                  <button
                    disabled={busy}
                    onClick={() =>
                      run(
                        'admin/close',
                        { thread: t.id, closed: !t.closed },
                        t.closed ? '已恢复留言' : '已暂停新留言',
                      )
                    }
                  >
                    {t.closed ? '恢复留言' : '暂停留言'}
                  </button>
                </div>
              ))
            : tab === 'mail'
              ? letters.slice(0, limit).map((m) => (
                  <article key={m.id} className="cm-review">
                    <h2>{m.subject}</h2>
                    <small>
                      收件人　{m.recipient}　·　{when(m.created)}
                    </small>
                    <div className="cm-mail">{m.body}</div>
                    <div className="cm-actions">
                      <a
                        href={m.link}
                        onClick={() => {
                          if (!m.unsubscribe) locate(new URL(m.link, location.origin).hash)
                        }}
                      >
                        {m.unsubscribe ? '查看回复' : '处理留言'} →
                      </a>
                      {m.unsubscribe && (
                        <a href={'/local/unsubscribe/#' + m.unsubscribe}>取消这条留言的提醒</a>
                      )}
                    </div>
                  </article>
                ))
              : visible.slice(0, limit).map((m) => {
                  const t = pages.get(m.thread),
                    parent = m.parent ? messages.get(m.parent) : undefined
                  const shown = publicItem(m)
                  return (
                    <article key={m.id} id={'review-' + m.id} className="cm-review">
                      <div className="cm-source">
                        <span data-state={m.state}>
                          {m.state === 'approved' && !shown ? '随上级隐藏' : states[m.state]}
                        </span>
                        {t ? (
                          <a href={siteURL + t.path + (shown ? '#comment-' + m.id : '#comments')}>
                            {t.title} ↗
                          </a>
                        ) : (
                          m.thread
                        )}
                        {!!t?.closed && <small>暂停留言</small>}
                      </div>
                      <div className="cm-entry">
                        <Portrait item={m} />
                        <div className="cm-words">
                          <Signature item={m} />
                          {!m.author && (
                            <small>
                              {m.email}
                              {!!m.subscribed && '　·　接收回复提醒'}
                            </small>
                          )}
                          {parent && (
                            <div className="cm-original">
                              回复 {parent.name}　{parent.body.slice(0, 120)}
                            </div>
                          )}
                          <Text text={m.body} />
                          <div className="cm-actions">
                            {m.state === 'trash' ? (
                              <button onClick={() => moderate(m.id, 'pending')}>
                                恢复至待审核
                              </button>
                            ) : (
                              <>
                                {m.state !== 'approved' && (
                                  <button onClick={() => moderate(m.id, 'approved')}>通过</button>
                                )}
                                {shown && !t?.closed && (
                                  <button
                                    onClick={() => {
                                      setReply(m.id)
                                      setBody('')
                                    }}
                                  >
                                    回复
                                  </button>
                                )}
                                {shown && !m.parent && (
                                  <button
                                    onClick={() => moderate(m.id, m.pinned ? 'unpin' : 'pin')}
                                  >
                                    {m.pinned ? '取消置顶' : '置顶'}
                                  </button>
                                )}
                                {m.state !== 'hidden' && (
                                  <button onClick={() => moderate(m.id, 'hidden')}>隐藏</button>
                                )}
                                {m.state !== 'spam' && !m.author && (
                                  <button onClick={() => moderate(m.id, 'spam')}>标为垃圾</button>
                                )}
                                <button onClick={() => setConfirming(m.id)}>删除</button>
                              </>
                            )}
                          </div>
                          {confirming === m.id && (
                            <div className="cm-actions">
                              <span>移入回收站后，相关回复也将隐藏。</span>
                              <button disabled={busy} onClick={() => moderate(m.id, 'trash')}>
                                确认移入
                              </button>
                              <button onClick={() => setConfirming(0)}>取消</button>
                            </div>
                          )}
                          {reply === m.id && (
                            <form onSubmit={(e) => submitReply(e, m)}>
                              <textarea
                                aria-label={'回复 ' + m.name}
                                autoFocus
                                required
                                maxLength={3000}
                                value={body}
                                onChange={(e) => setBody(e.target.value)}
                                placeholder="以一杯为品的身份回复……"
                              />
                              <div className="cm-actions">
                                <button className="cm-primary" disabled={busy}>
                                  发表回复 →
                                </button>
                                <button type="button" onClick={() => setReply(0)}>
                                  取消
                                </button>
                              </div>
                            </form>
                          )}
                        </div>
                      </div>
                    </article>
                  )
                })}
          {tab !== 'pages' && count > limit && (
            <button onClick={() => setLimit(limit + 15)}>继续查看 ↓</button>
          )}
        </div>
      </div>
    </section>
  )
}

export function Unsubscribe() {
  const [state, setState] = useState('')
  async function cancel() {
    try {
      await request('unsubscribe', { token: location.hash.slice(1) })
      setState('已取消这条留言的后续回复提醒。')
    } catch (e) {
      setState((e as Error).message)
    }
  }
  return (
    <section className="cm cm-admin cm-gate">
      <h1>回复提醒</h1>
      <div role="status">{state || '取消后，这条留言收到新回复时将不再通知你。'}</div>
      {!state && (
        <button className="cm-primary" onClick={cancel}>
          取消订阅
        </button>
      )}
      {local ? <a href="/local/admin/#mail">返回模拟信箱 →</a> : <a href={siteURL}>返回博客 →</a>}
    </section>
  )
}
