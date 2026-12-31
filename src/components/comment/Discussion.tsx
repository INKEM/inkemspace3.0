import { useEffect, useRef, useState, type FormEvent } from 'react'
import { local, request, Portrait, Signature, Text, type Message } from './shared'

type Page = { closed: boolean; items: Message[] }
const storageKey = 'ink:comment-profile'
const empty = { name: '', email: '', website: '' }
const idOf = (id: number) => 'comment-' + id

function Conversation({ items, onReply }: { items: Message[]; onReply?: (m: Message) => void }) {
  const byParent = new Map<number | null, Message[]>()
  for (const item of items) {
    if (!byParent.has(item.parent)) byParent.set(item.parent, [])
    byParent.get(item.parent)!.push(item)
  }
  function branch(item: Message, depth: number, parent?: string): JSX.Element {
    const children = byParent.get(item.id)
    return (
      <li id={idOf(item.id)} key={item.id}>
        <div className="cm-entry">
          <Portrait item={item} />
          <div className="cm-words">
            <Signature item={item} />
            {parent && (
              <a className="cm-parent" href={'#' + idOf(item.parent!)}>
                回复 {parent}
              </a>
            )}
            <Text text={item.body} />
            {onReply && (
              <button
                type="button"
                className="cm-reply"
                onClick={() => onReply(item)}
                aria-label={'回复 ' + item.name}
              >
                回复 ↩
              </button>
            )}
          </div>
        </div>
        {children && (
          <ol className={depth < 2 ? 'cm-indent' : ''}>
            {children
              .slice()
              .reverse()
              .map((c) => branch(c, depth + 1, item.name))}
          </ol>
        )}
      </li>
    )
  }
  return <ol className="cm-tree">{byParent.get(null)?.map((m) => branch(m, 0))}</ol>
}

export function Discussion({ thread }: { thread: string }) {
  const [page, setPage] = useState<Page>()
  const [failure, setFailure] = useState('')
  const [reply, setReply] = useState<Message>()
  const [posting, setPosting] = useState(false)
  const [notice, setNotice] = useState('')
  const [body, setBody] = useState('')
  const [preview, setPreview] = useState(false)
  const [identity, setIdentity] = useState(empty)
  const [remember, setRemember] = useState(false)
  const editor = useRef<HTMLTextAreaElement>(null)
  const form = useRef<HTMLFormElement>(null)
  const generation = useRef(0)

  async function refresh() {
    const n = ++generation.current
    setFailure('')
    try {
      const data = await request<Page>('comments?thread=' + encodeURIComponent(thread))
      if (n === generation.current) setPage(data)
    } catch (e) {
      if (n === generation.current) setFailure((e as Error).message)
    }
  }
  useEffect(() => {
    try {
      const saved = localStorage.getItem(storageKey)
      if (saved) {
        setIdentity(JSON.parse(saved))
        setRemember(true)
      }
    } catch {}
    refresh()
    const sync = () => {
      if (document.visibilityState === 'visible') refresh()
    }
    document.addEventListener('visibilitychange', sync)
    return () => document.removeEventListener('visibilitychange', sync)
  }, [thread])
  const loaded = !!page
  useEffect(() => {
    if (loaded && /^#comment-\d+$/.test(location.hash))
      document.getElementById(location.hash.slice(1))?.scrollIntoView()
  }, [loaded])

  function respond(item: Message) {
    setReply(item)
    setPreview(false)
    setNotice('')
    requestAnimationFrame(() => {
      form.current?.scrollIntoView({ block: 'center' })
      editor.current?.focus({ preventScroll: true })
    })
  }
  async function send(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    if (posting) return
    const data = new FormData(e.currentTarget)
    setPosting(true)
    setNotice('')
    try {
      const result = await request<{ state: string; id: number }>('comments', {
        thread,
        ...identity,
        body,
        parent: reply?.id,
        notify: data.has('notify'),
        company: data.get('company'),
      })
      try {
        if (remember) localStorage.setItem(storageKey, JSON.stringify(identity))
      } catch {}
      setBody('')
      setPreview(false)
      setReply(undefined)
      setNotice(result.state === 'pending' ? '留言已收到，博主审核后就会显示。' : '留言已发表。')
      await refresh()
      if (result.state === 'approved')
        requestAnimationFrame(() =>
          document.getElementById(idOf(result.id))?.scrollIntoView({ block: 'center' }),
        )
    } catch (e) {
      setNotice((e as Error).message)
    } finally {
      setPosting(false)
    }
  }
  return (
    <section className="cm cm-reader" aria-label="读者留言">
      <div className="cm-heading">
        <h2>
          {thread.startsWith('collection:') ? '读者来信' : '留言'}{' '}
          <small>{page ? String(page.items.length).padStart(2, '0') : '…'}</small>
        </h2>
        {local && (
          <a href="/local/admin/" className="cm-local" target="_blank" rel="noopener">
            本地预览 · 管理留言 ↗
          </a>
        )}
      </div>
      {page?.closed ? (
        <div role="status">这里已暂停新留言，仍可阅读以往的讨论。</div>
      ) : (
        <form method="post" onSubmit={send} ref={form}>
          <div className="cm-fields">
            {(['name', 'email', 'website'] as const).map((key, i) => (
              <label key={key}>
                {['昵称', '邮箱', '个人网站'][i]}{' '}
                <small>{['必填', '必填 · 不公开', '选填'][i]}</small>
                <input
                  required={i !== 2}
                  name={key}
                  type={['text', 'email', 'url'][i]}
                  autoComplete={['nickname', 'email', 'url'][i]}
                  maxLength={[32, 254, 500][i]}
                  placeholder={['怎么称呼你？', 'you@example.com', 'https://'][i]}
                  value={identity[key]}
                  onChange={(e) => setIdentity({ ...identity, [key]: e.target.value })}
                />
              </label>
            ))}
          </div>
          <input hidden tabIndex={-1} aria-hidden="true" name="company" autoComplete="off" />
          {reply && (
            <div className="cm-target">
              <span>
                回复 {reply.name}　{reply.body.slice(0, 60)}
              </span>
              <button type="button" onClick={() => setReply(undefined)}>
                取消回复
              </button>
            </div>
          )}
          <div className="cm-edit">
            <label htmlFor="cm-body">正文</label>
            <button
              type="button"
              disabled={!body.trim() && !preview}
              onClick={() => setPreview(!preview)}
            >
              {preview ? '继续编辑' : '预览'}
            </button>
          </div>
          {preview ? (
            <div className="cm-preview">
              <Text text={body} />
            </div>
          ) : (
            <textarea
              id="cm-body"
              name="body"
              ref={editor}
              required
              maxLength={3000}
              rows={4}
              placeholder={reply ? '写下你的回复……' : '读到这里，你想说些什么？'}
              value={body}
              onChange={(e) => setBody(e.target.value)}
            />
          )}
          <div className="cm-help">
            <details>
              <summary>支持 Markdown</summary>
              <span>**加粗**　*斜体*　`代码`　[文字](https://…)　&gt; 引用</span>
            </details>
            <span>{body.length} / 3000</span>
          </div>
          <div className="cm-send">
            <div className="cm-checks">
              <label>
                <input
                  type="checkbox"
                  checked={remember}
                  onChange={(e) => {
                    setRemember(e.target.checked)
                    if (!e.target.checked)
                      try {
                        localStorage.removeItem(storageKey)
                      } catch {}
                  }}
                />
                记住我的信息
              </label>
              <label>
                <input type="checkbox" name="notify" />
                有回复时邮件提醒我
              </label>
            </div>
            <button className="cm-primary" disabled={posting}>
              {posting ? '提交中…' : reply ? '发表回复 →' : '发表留言 →'}
            </button>
          </div>
          <div className="cm-note" role="status">
            {notice ||
              (local
                ? '首次留言需审核。预览期间邮件只存入本地模拟信箱。'
                : '首次留言需审核。邮箱用于识别留言者和发送你选择接收的回复提醒。')}
          </div>
        </form>
      )}
      {failure && (
        <div role="alert">
          {failure} <button onClick={refresh}>重新加载</button>
        </div>
      )}
      {page ? (
        <Conversation items={page.items} onReply={page.closed ? undefined : respond} />
      ) : (
        !failure && <div className="cm-note">正在读入留言…</div>
      )}
      {page && !page.items.length && !page.closed && <div className="cm-empty">还没有人留言。</div>}
    </section>
  )
}
