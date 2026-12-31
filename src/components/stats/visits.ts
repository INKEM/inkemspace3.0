const key = 'inkem.visitor.v1'

export const exclusionKey = 'umami.disabled'

export function isExcluded() {
  return localStorage.getItem(exclusionKey) === '1'
}

function visitorId() {
  try {
    const existing = localStorage.getItem(key)
    if (
      existing &&
      /^[\da-f]{8}-[\da-f]{4}-4[\da-f]{3}-[89ab][\da-f]{3}-[\da-f]{12}$/i.test(existing)
    )
      return existing
    const id = crypto.randomUUID()
    localStorage.setItem(key, id)
    return id
  } catch {
    // Without persistent storage we can count a view, but cannot deduplicate a visitor.
    return null
  }
}

function valid(n: unknown): n is number {
  return typeof n === 'number' && Number.isSafeInteger(n) && n >= 0
}

export async function countVisit(target: HTMLElement) {
  if (
    navigator.doNotTrack === '1' ||
    ('globalPrivacyControl' in navigator && navigator.globalPrivacyControl)
  )
    return
  const article = document.querySelector<HTMLElement>('[data-page-views]')
  const page = article ? article.dataset.pageViews || location.pathname : null
  let readOnly = true
  try {
    readOnly = isExcluded()
  } catch {
    // Never count a visit when the saved preference cannot be read.
  }
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 5000)
  try {
    const response = await fetch('/api/visits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'omit',
      referrerPolicy: 'origin',
      redirect: 'error',
      body: JSON.stringify(readOnly ? { readOnly, page } : { visitor: visitorId(), page }),
      signal: controller.signal,
    })
    if (response.status !== 200) return
    const { visitors, views, pageViews } = await response.json()
    if (!valid(visitors) || !valid(views) || visitors > views) return
    const format = new Intl.NumberFormat('zh-CN')
    target.querySelector('[data-visitors]')!.textContent = format.format(visitors)
    target.querySelector('[data-views]')!.textContent = format.format(views)
    target.hidden = false
    if (article && valid(pageViews) && pageViews <= views) {
      article.textContent = format.format(pageViews)
      article.parentElement!.hidden = false
    }
  } catch {
    // Keep the page readable with counters hidden during network outages.
  } finally {
    clearTimeout(timer)
  }
}
