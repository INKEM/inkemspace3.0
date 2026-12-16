import { useEffect, useRef, useState } from 'react'
import { useSetAtom } from 'jotai'
import { themeAtom } from '@/store/theme'
import { SearchButton, type SearchWork } from './SearchButton'

export function ReadingTools({
  works,
  path,
  bookLinks,
}: {
  works: SearchWork[]
  path: string
  bookLinks?: string[]
}) {
  const [open, setOpen] = useState(false)
  const controls = useRef<HTMLDivElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const setTheme = useSetAtom(themeAtom)
  const candidates =
    bookLinks ?? works.filter((work) => work.href !== path).map((work) => work.href)

  function closeMenu() {
    if (!open) return
    setOpen(false)
    toggle.current?.focus()
  }

  useEffect(() => {
    if (!open) return
    function outside(event: Event) {
      if (!controls.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
    }
  }, [open])

  function randomWork() {
    closeMenu()
    location.assign(candidates[Math.floor(Math.random() * candidates.length)])
  }

  function toggleTheme() {
    setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark')
    closeMenu()
  }

  return (
    <div
      className="controls"
      ref={controls}
      onKeyDown={(event) => {
        if (event.key === 'Escape') closeMenu()
      }}
    >
      <button
        type="button"
        className="more-tools"
        aria-label="阅读工具"
        aria-expanded={open}
        aria-controls="reading-actions"
        ref={toggle}
        onClick={() => setOpen(!open)}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true" className="filled">
          <circle cx="4" cy="12" r="1.7" />
          <circle cx="12" cy="12" r="1.7" />
          <circle cx="20" cy="12" r="1.7" />
        </svg>
      </button>
      <div className="actions" id="reading-actions">
        {candidates.length > 0 && (
          <button type="button" className="dice" aria-label="随便读一篇" onClick={randomWork}>
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <g transform="rotate(-14 12 12)">
                <rect x="3.2" y="3.2" width="17.6" height="17.6" rx="3.2" />
                <g className="filled">
                  <circle cx="7.8" cy="7.8" r="1.25" />
                  <circle cx="7.8" cy="16.2" r="1.25" />
                  <circle cx="16.2" cy="16.2" r="1.25" />
                  <circle cx="16.2" cy="7.8" r="1.25" />
                  <circle cx="12" cy="12" r="1.55" fill="var(--ruby)" />
                </g>
              </g>
            </svg>
            <span>随便读一篇</span>
          </button>
        )}
        <SearchButton works={works} onOpen={closeMenu} />
        <button type="button" className="lighting" aria-label="切换明暗模式" onClick={toggleTheme}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <circle cx="12" cy="12" r="9.1" />
            <path className="filled" d="M12 2.9a9.1 9.1 0 0 1 0 18.2z" />
          </svg>
          <span className="to-light">浅色模式</span>
          <span className="to-dark">深色模式</span>
        </button>
      </div>
    </div>
  )
}
