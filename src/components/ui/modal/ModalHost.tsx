import { lazy, Suspense, useEffect, useState } from 'react'
import { useAtomValue } from 'jotai'
import { modalStackAtom } from '@/store/modalStack'

const Dialogs = lazy(() =>
  import('./ModalStack').then(({ ModalStack }) => ({ default: ModalStack })),
)

export function ModalHost() {
  const open = useAtomValue(modalStackAtom).length > 0
  // Keep the stack mounted after first use so closing animations can finish.
  const [mounted, setMounted] = useState(false)
  useEffect(() => {
    if (open) setMounted(true)
  }, [open])
  if (!open && !mounted) return null

  return (
    <Suspense
      fallback={
        <span className="sr-only" role="status">
          正在加载…
        </span>
      }
    >
      <Dialogs />
    </Suspense>
  )
}
