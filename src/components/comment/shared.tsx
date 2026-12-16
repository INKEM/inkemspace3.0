import type { ReactNode } from 'react'
import { author } from '@/config.json'
import './comments.css'

export const local = import.meta.env.PUBLIC_LOCAL_COMMENTS === '1'
export const siteURL = local ? '' : 'https://www.inkem.space'
const service = 'https://comments.inkem.space'
export interface Message {
  id: number
  name: string
  website: string
  parent: number | null
  body: string
  created: number
  author: number
  pinned: number
}
export async function request<T>(path: string, body?: object): Promise<T> {
  const admin = path.startsWith('admin/')
  if (!local && ![siteURL, service].includes(location.origin)) throw new Error('请在正式站点留言。')
  const base = local ? '' : admin ? service + '/admin' : service
  const result = await fetch(base + '/api/' + path, {
    credentials: 'include',
    redirect: 'error',
    ...(body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : {}),
    signal: AbortSignal.timeout(12000),
  }).catch(() => {
    throw new Error('连接失败，请稍后重试。')
  })
  if (result.status === 401 && !local) throw new Error('登录已过期，请刷新页面重新验证。')
  const data = await result.json()
  if (!result.ok) throw new Error(data.error || '操作未成功，请重试。')
  return data
}

export function when(date: number) {
  const d = new Date(date)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}.${pad(d.getMonth() + 1)}.${pad(d.getDate())}  ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

// Only produce React text and explicitly supported elements. Raw HTML stays text.
function inline(text: string) {
  const nodes: ReactNode[] = []
  let start = 0
  for (const match of text.matchAll(
    /(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\))/gi,
  )) {
    const i = match.index!,
      s = match[0]
    nodes.push(text.slice(start, i))
    nodes.push(
      match[3] ? (
        <a key={i} href={match[3]} rel="nofollow noopener noreferrer ugc" target="_blank">
          {match[2]}
        </a>
      ) : s.startsWith('`') ? (
        <code key={i}>{s.slice(1, -1)}</code>
      ) : s.startsWith('**') ? (
        <strong key={i}>{s.slice(2, -2)}</strong>
      ) : (
        <em key={i}>{s.slice(1, -1)}</em>
      ),
    )
    start = i + s.length
  }
  return [...nodes, text.slice(start)]
}
export function Text({ text }: { text: string }) {
  return (
    <div className="cm-text">
      {text
        .split(/\n{2,}/)
        .map((block, i) =>
          block.startsWith('> ') ? (
            <blockquote key={i}>{inline(block.replace(/^> /gm, ''))}</blockquote>
          ) : (
            <div key={i}>{inline(block)}</div>
          ),
        )}
    </div>
  )
}
const marks = [
  <path d="M3 23 15 3l12 20z M3 9h24L15 29z" />,
  <>
    <circle cx="12" cy="16" r="10" />
    <circle cx="20" cy="16" r="10" />
    <path d="M16 3v26" />
  </>,
  <>
    <path d="M2 16 16 2l14 14-14 14z" />
    <circle cx="16" cy="16" r="8" />
    <circle cx="16" cy="16" r="2" fill="currentColor" />
  </>,
  <>
    <path d="m5 27 11-22 11 22M5 16h22M5 22h22" />
    <circle cx="23" cy="7" r="3" fill="currentColor" />
  </>,
  <>
    <circle cx="16" cy="16" r="13" />
    <path d="M3 16h26M5 22h22M9 27h14M16 3v13" />
  </>,
  <path d="M4 4h24v24H4zM4 16 16 4l12 12-12 12zM4 4l24 24M28 4 4 28" />,
]
export function Portrait({ item }: { item: Message }) {
  if (item.author) return <img className="cm-avatar" src={siteURL + author.avatarSmall} alt="" />
  const code = Array.from(item.name).reduce((n, c) => (n * 31 + c.codePointAt(0)!) >>> 0, 0)
  return (
    <svg
      className="cm-avatar"
      viewBox="0 0 32 32"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      aria-hidden="true"
    >
      {marks[((code ^ (code >>> 5)) >>> 0) % marks.length]}
    </svg>
  )
}
export function Signature({ item }: { item: Message }) {
  return (
    <div className="cm-sign">
      {item.website ? (
        <a href={item.website} rel="ugc nofollow noopener noreferrer" target="_blank">
          {item.name} ↗
        </a>
      ) : (
        <b>{item.name}</b>
      )}
      {!!item.author && <span className="cm-stamp">博主</span>}
      {!!item.pinned && <span className="cm-pin">置顶</span>}
      <time dateTime={new Date(item.created).toISOString()}>{when(item.created)}</time>
    </div>
  )
}
