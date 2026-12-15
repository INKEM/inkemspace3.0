import { motion } from 'framer-motion'
import { useCurrentModal, useModal } from '@/components/ui/modal'
import { useEffect, useState } from 'react'
import { useDebounceValue } from '@/hooks/useDebounceValue'

let pagefind: any = null
async function loadPagefind() {
  if (import.meta.env.PROD && !pagefind) {
    const url = '/pagefind/pagefind.js'
    pagefind = await import(/* @vite-ignore */ url)
  }
}

export function SearchButton() {
  const { present } = useModal()

  const openModal = () => {
    if (import.meta.env.DEV) {
      window.location.href = '/notes/#search'
      return
    }
    present({
      content: <SearchPanel />,
    })
  }

  useSearchKeyboardEvents({ onOpen: openModal })

  return (
    <button
      className="search-button"
      type="button"
      aria-label="全站搜索"
      title="全站搜索"
      onClick={openModal}
    >
      <svg
        viewBox="0 0 24 24"
        width="21"
        height="21"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        aria-hidden="true"
      >
        <circle cx="10" cy="10" r="7.2" />
        <path d="m15.5 15.5 6 6" />
      </svg>
    </button>
  )
}

function SearchPanel() {
  const [keyword, setKeyword] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [results, setResults] = useState<any[]>([])
  const debouncedKeyword = useDebounceValue(keyword, 350)

  const { dismiss } = useCurrentModal()

  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let cancelled = false
    async function search() {
      setFailed(false)
      setResults([])
      const query = debouncedKeyword.trim()
      setIsLoading(Boolean(query))
      if (!query) return
      try {
        await loadPagefind()
        const res = await pagefind.search(query)
        const matches = await Promise.all(res.results.map((r: any) => r.data()))
        if (!cancelled) setResults(matches)
      } catch {
        if (!cancelled) setFailed(true)
      } finally {
        if (!cancelled) setIsLoading(false)
      }
    }
    search()
    return () => {
      cancelled = true
    }
  }, [debouncedKeyword])

  let resultList = null
  if (failed) {
    resultList = (
      <p>
        全站索引暂时无法加载。
        <a href="/notes/" className="text-accent">
          查看作品目录
        </a>
      </p>
    )
  } else if (isLoading) {
    resultList = (
      <div className="h-full flex items-center justify-center">
        <svg
          xmlns="http://www.w3.org/2000/svg"
          width="2em"
          viewBox="0 0 24 24"
          className="animate-spin"
        >
          <path
            fill="currentColor"
            d="M12 2a1 1 0 0 1 1 1v3a1 1 0 1 1-2 0V3a1 1 0 0 1 1-1m0 15a1 1 0 0 1 1 1v3a1 1 0 1 1-2 0v-3a1 1 0 0 1 1-1m8.66-10a1 1 0 0 1-.366 1.366l-2.598 1.5a1 1 0 1 1-1-1.732l2.598-1.5A1 1 0 0 1 20.66 7M7.67 14.5a1 1 0 0 1-.367 1.366l-2.598 1.5a1 1 0 1 1-1-1.732l2.598-1.5a1 1 0 0 1 1.366.366M20.66 17a1 1 0 0 1-1.366.366l-2.598-1.5a1 1 0 0 1 1-1.732l2.598 1.5A1 1 0 0 1 20.66 17M7.67 9.5a1 1 0 0 1-1.367.366l-2.598-1.5a1 1 0 1 1 1-1.732l2.598 1.5A1 1 0 0 1 7.67 9.5"
          />
        </svg>
      </div>
    )
  } else if (keyword.length === 0) {
    resultList = (
      <div className="h-full flex items-center justify-center">
        <svg xmlns="http://www.w3.org/2000/svg" width="2em" viewBox="0 0 24 24">
          <path
            fill="currentColor"
            d="m18.031 16.617l4.283 4.282l-1.415 1.415l-4.282-4.283A8.96 8.96 0 0 1 11 20c-4.968 0-9-4.032-9-9s4.032-9 9-9s9 4.032 9 9a8.96 8.96 0 0 1-1.969 5.617m-2.006-.742A6.98 6.98 0 0 0 18 11c0-3.867-3.133-7-7-7s-7 3.133-7 7s3.133 7 7 7a6.98 6.98 0 0 0 4.875-1.975z"
          />
        </svg>
      </div>
    )
  } else if (results.length === 0) {
    resultList = (
      <div className="h-full flex items-center justify-center">
        <div className="flex flex-col items-center gap-2">
          <svg xmlns="http://www.w3.org/2000/svg" width="2em" viewBox="0 0 24 24">
            <path
              fill="currentColor"
              d="M11 11v2l-5.327 6H11v2H3v-2l5.326-6H3v-2zm10-8v2l-5.327 6H21v2h-8v-2l5.326-6H13V3z"
            />
          </svg>
          <div>没有找到相关内容</div>
        </div>
      </div>
    )
  } else {
    resultList = (
      <>
        <div className="text-sm px-3 mb-2">找到以下 {results.length} 条结果</div>
        {results.map((item) => {
          return (
            <a
              href={item.url}
              key={item.url}
              className="hover:bg-accent/10 rounded block px-3 py-2"
              onClick={dismiss}
            >
              <div className="font-semibold">{item.meta.title}</div>
              <p className="text-sm" dangerouslySetInnerHTML={{ __html: item.excerpt }}></p>
            </a>
          )
        })}
      </>
    )
  }

  return (
    <motion.div
      className="bg-primary rounded-lg w-[90vw] h-[80vh] max-w-[680px] max-h-[480px] border border-primary flex flex-col"
      initial={{ y: 20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      exit={{ y: 20, opacity: 0 }}
    >
      <input
        className="px-4 py-3 outline-none bg-transparent border-b border-primary"
        type="text"
        aria-label="全站搜索"
        placeholder="搜索作品与知识归档"
        maxLength={64}
        value={keyword}
        onChange={(e) => setKeyword(e.target.value)}
      />
      <div className="px-4 py-3 overflow-y-auto grow">{resultList}</div>
      <div className="px-3 py-2 flex justify-between">
        <button type="button" className="text-sm text-accent" onClick={dismiss}>
          关闭
        </button>
        <a
          href="https://pagefind.app/"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center "
        >
          <span className="mr-2 text-xs">Search by</span>
          <span className="font-semibold">pagefind</span>
        </a>
      </div>
    </motion.div>
  )
}

function useSearchKeyboardEvents({ onOpen }: { onOpen: () => void }) {
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key.toLowerCase() === 'k' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault()
        if (document.querySelector('[role=dialog]')) return
        onOpen()
      }
    }

    window.addEventListener('keydown', handleKeyDown)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [onOpen])
}
