import { motion } from 'framer-motion'
import { useCurrentModal } from '@/components/ui/modal/hooks'
import { useEffect, useState } from 'react'
import { useDebounceValue } from '@/hooks/useDebounceValue'
import type { SearchWork } from './SearchButton'

type Match = { url: string; meta: { title: string }; excerpt: string }
type Pagefind = {
  search: (query: string) => Promise<{ results: { data: () => Promise<Match> }[] }>
}

let pagefind: Pagefind
async function loadPagefind() {
  if (!pagefind) {
    const url = '/pagefind/pagefind.js'
    pagefind = await import(/* @vite-ignore */ url)
  }
  return pagefind
}

export default function SearchPanel({
  works,
  trigger,
}: {
  works: SearchWork[]
  trigger: Element | null
}) {
  const { dismiss } = useCurrentModal()
  const [keyword, setKeyword] = useState('')
  const term = keyword.trim().toLowerCase()
  const query = useDebounceValue(term, 250)
  const [response, setResponse] = useState<{ query: string; matches: Match[] | null }>()

  useEffect(() => {
    return () => {
      if (trigger instanceof HTMLElement) trigger.focus({ preventScroll: true })
    }
  }, [trigger])

  useEffect(() => {
    if (!query || import.meta.env.DEV) return
    let cancelled = false
    async function search() {
      try {
        const index = await loadPagefind()
        const res = await index.search(query)
        const matches = await Promise.all(res.results.map((r) => r.data()))
        if (!cancelled) setResponse({ query, matches })
      } catch {
        if (!cancelled) setResponse({ query, matches: null })
      }
    }
    search()
    return () => {
      cancelled = true
    }
  }, [query])

  // 先在作品目录里匹配编号、专栏和标题，再补充正文及知识归档的结果。
  const key = term.replace(/^(?:nº|no\.?|#)\s*(?=\d+$)/, '').replace(/\s+/g, '')
  const direct = works.filter((work) =>
    `${work.serial} ${work.series} ${work.title}`.toLowerCase().replace(/\s+/g, '').includes(key),
  )
  const shown = new Set(direct.map((work) => work.href))
  const matches = response?.query === term ? response.matches : undefined
  const pending = import.meta.env.PROD && term && matches === undefined
  const extra = matches?.filter((item) => !shown.has(decodeURI(item.url).replace(/\/$/, ''))) ?? []
  return (
    <motion.div
      className="work-search"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.15 }}
    >
      <div className="search-field">
        <input
          type="search"
          aria-label="全站搜索"
          placeholder={import.meta.env.DEV ? '搜索篇名、专栏或编号' : '搜索作品与知识归档'}
          maxLength={64}
          value={keyword}
          onChange={(e) => setKeyword(e.target.value)}
        />
        <button type="button" aria-label="关闭搜索" onClick={dismiss}>
          <svg
            width="20"
            height="20"
            viewBox="0 0 20 20"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            aria-hidden="true"
          >
            <path d="M3 3l14 14M3 17L17 3" />
          </svg>
        </button>
      </div>
      <div className="search-results" key={term}>
        {direct.map((work) => (
          <a href={work.href} key={work.href} onClick={dismiss}>
            <small>
              Nº {work.serial}　{work.series}
            </small>
            <span>{work.title}</span>
          </a>
        ))}
        {extra.map((item) => (
          <a href={item.url} key={item.url} onClick={dismiss}>
            <span>
              {item.meta.title}
              <small className="excerpt" dangerouslySetInnerHTML={{ __html: item.excerpt }} />
            </span>
          </a>
        ))}
        <div role="status">
          {pending ? (
            <p>正在搜索正文…</p>
          ) : matches === null ? (
            <p>全文索引暂时无法加载，可按篇名、专栏或编号查找作品。</p>
          ) : (
            direct.length + extra.length === 0 && <p>没有找到匹配的内容。</p>
          )}
        </div>
      </div>
    </motion.div>
  )
}
