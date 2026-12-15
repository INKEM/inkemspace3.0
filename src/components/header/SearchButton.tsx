import { useEffect, useRef } from 'react'
import { useModal } from '@/components/ui/modal/hooks'

export type SearchWork = { href: string; title: string; serial: string; series: string }

export function SearchButton({
  works = [],
  onOpen,
}: {
  works?: SearchWork[]
  onOpen?: () => void
}) {
  const { present } = useModal()

  const loading = useRef(false)
  const openModal = async () => {
    if (loading.current) return
    loading.current = true
    onOpen?.()
    const trigger = document.activeElement
    try {
      // Fetch both chunks together on first use, without blocking the reading controls.
      const [{ default: SearchPanel }] = await Promise.all([
        import('./SearchPanel'),
        import('@/components/ui/modal/ModalStack'),
      ])
      present({ content: <SearchPanel works={works} trigger={trigger} /> })
    } catch {
      window.alert('搜索暂时无法加载，请稍后重试。')
    } finally {
      loading.current = false
    }
  }

  useSearchKeyboardEvents({ onOpen: openModal })

  return (
    <button
      className="search-button"
      type="button"
      aria-label="搜索作品"
      aria-haspopup="dialog"
      onClick={openModal}
    >
      <svg
        viewBox="0 0 24 24"
        width="22"
        height="22"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.65"
        strokeLinecap="round"
        aria-hidden="true"
      >
        <circle cx="10.25" cy="10.25" r="7.45" />
        <path d="m15.65 15.65 5.7 5.7" />
      </svg>
      {works.length > 0 && <span>搜索作品</span>}
    </button>
  )
}

function useSearchKeyboardEvents({ onOpen }: { onOpen: () => void }) {
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key.toLowerCase() === 'k' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault()
        if (document.querySelector('[role=dialog], dialog[open]')) return
        onOpen()
      }
    }

    window.addEventListener('keydown', handleKeyDown)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [onOpen])
}
