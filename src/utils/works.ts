import type { CollectionEntry } from 'astro:content'
import numbers from '@/work-numbers.json'

type Work = CollectionEntry<'notes'>
const serials = new Map(Object.entries(numbers))
if (
  new Set(serials.values()).size !== serials.size ||
  [...serials.values()].some((n) => !Number.isSafeInteger(n) || n < 1)
) {
  throw new Error('src/work-numbers.json 中的作品编号必须是唯一的正整数')
}

export function workNumber(note: Work) {
  const number = serials.get(note.slug)
  if (!number) throw new Error(`请在 src/work-numbers.json 中为 ${note.slug} 分配新的作品编号`)
  return String(number).padStart(3, '0')
}

export type NumberedWork = Work & { seriesNumber: string }

// 在完整作品集上编号，避免按标签或专栏筛选时重新计数。手写期数（包括 0）优先。
export function numberBySeries(notes: Work[]): NumberedWork[] {
  const reserved = new Map<string, Set<number>>()
  const next = new Map<string, number>()
  for (const {
    data: { series, issue },
  } of notes) {
    if (issue === undefined) continue
    const taken = reserved.get(series) ?? new Set<number>()
    if (taken.has(issue)) throw new Error(`「${series}」的专栏编号 ${issue} 重复`)
    taken.add(issue)
    reserved.set(series, taken)
  }
  return [...notes]
    .sort(
      (a, b) =>
        a.data.date.valueOf() - b.data.date.valueOf() ||
        Number(workNumber(a)) - Number(workNumber(b)),
    )
    .map((note) => {
      const { series, issue } = note.data
      let n = issue ?? next.get(series) ?? 1
      if (issue === undefined) {
        while (reserved.get(series)?.has(n)) n++
        next.set(series, n + 1)
      }
      return { ...note, seriesNumber: String(n).padStart(2, '0') }
    })
    .reverse()
}

export function workList(notes: NumberedWork[]) {
  return Promise.all(
    notes.map(async (note) => {
      const { remarkPluginFrontmatter } = await note.render()
      return { note, words: remarkPluginFrontmatter.workWords as number }
    }),
  )
}

export const series = {
  迷思: 'fiction',
  杂记: 'journal',
  漫谈: 'essays',
  我: 'memoir',
  特殊: 'special',
} as const

export function workTitle(note: Work) {
  // 旧连载的原始标题保留在 RSS，页面单独显示系列与期数。
  return note.data.title.replace(/^【我】#\d+\s*/, '')
}

const dateFormatter = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai' })
export function workDate(date: Date) {
  return dateFormatter.format(date).replaceAll('-', '.')
}

export function nextWork(note: Work, notes: Work[]) {
  const peers = notes.filter((entry) => entry.data.series === note.data.series)
  if (note.data.series === '我') peers.reverse()
  const index = peers.indexOf(note)
  return peers[index + 1] ?? peers[index - 1] ?? notes.find((entry) => entry !== note)
}
