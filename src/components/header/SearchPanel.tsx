import { motion } from 'framer-motion'
import { useCurrentModal } from '@/components/ui/modal/hooks'
import { useEffect, useState } from 'react'
import { useDebounceValue } from '@/hooks/useDebounceValue'
import type { SearchWork } from './SearchButton'

import { entries } from '@/data/lanshan'
import { poems } from '@/data/volume-02'
import { sections, dateLabel } from '@/data/collections'

// 和搜索面板一起按需加载篇目，正文由 Pagefind 建索引。
const bookWorks = [...entries, ...poems].map((entry) => ({
  href: entry.href,
  title: entry.title,
  serial: entry.number,
  series: entry.book.label + ' · ' + sections[entry.part],
  credit: [entry.slug === 'wuti' ? '' : entry.author, dateLabel(entry.date), entry.hint]
    .filter(Boolean)
    .join('　'),
  keywords: [
    entry.author,
    entry.part === 'unfinished' || entry.part === 'playful' ? '拾遗' : '',
    entry.kind === 'fiction' ? '微小说' : '',
    entry.date,
  ].join(' '),
}))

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
        // 已命中文集篇名或署名时，避免把正文里零散的同字误作整句命中。
        const exact =
          /^[\p{Script=Han}]{2,}$/u.test(query) &&
          bookWorks.some((work) =>
            [work.title, work.credit, work.series, work.keywords].some((field) =>
              field.includes(query),
            ),
          )
        const res = await index.search(exact ? `"${query}"` : query)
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
  const terms = term.split(/\s+/)
  const all: (SearchWork | (typeof bookWorks)[number])[] = [...works, ...bookWorks]
  const direct = all.filter((work) => {
    if ('credit' in work) {
      const text = [work.series, work.serial, work.title, work.credit, work.keywords]
        .join(' ')
        .toLowerCase()
      return terms.every((token) => text.includes(token))
    }
    return `${work.serial} ${work.series} ${work.title}`
      .toLowerCase()
      .replace(/\s+/g, '')
      .includes(key)
  })
  const normalize = (href: string) => decodeURI(href.split('#')[0]).replace(/\/$/, '')
  const shown = new Set(direct.map((work) => normalize(work.href)))
  const matches = response?.query === term ? response.matches : undefined
  const pending = import.meta.env.PROD && term && matches === undefined
  const extra = matches?.filter((item) => !shown.has(normalize(item.url))) ?? []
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
          placeholder={import.meta.env.DEV ? '搜索篇名、作者、专栏或编号' : '搜索作品与知识归档'}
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
            {'credit' in work ? (
              <span>
                <small className="book-result">
                  {work.series} {work.serial}　{work.credit}
                </small>
                {work.title}
              </span>
            ) : (
              <>
                <small>
                  Nº {work.serial}　{work.series}
                </small>
                <span>{work.title}</span>
              </>
            )}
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
