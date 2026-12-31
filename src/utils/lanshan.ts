import { entries } from '@/data/lanshan'
import { poems } from '@/data/volume-02'
import type { Entry } from '@/data/collections'

const all = [...entries, ...poems]
const sourcePath = (work: Entry) => `../data/${work.book.folder}/${work.slug}.txt`

// 正文只在构建端读取。纯文本保留诗行、空行及原稿中的 ** 等符号。
const sources = import.meta.glob<string>(['../data/lanshan/*.txt', '../data/volume-02/*.txt'], {
  eager: true,
  import: 'default',
  query: '?raw',
})

// 在构建时防止同名文件覆盖页面，以及录入正文后漏列目录。
const slugs = new Set(['index', 'contents', 'gleanings', 'playful', 'letters'])
for (const work of all) {
  if (slugs.has(work.slug)) throw new Error(`文集篇目标识重复：${work.slug}`)
  slugs.add(work.slug)
}
for (const path of Object.keys(sources)) {
  if (!all.some((work) => path === sourcePath(work))) {
    throw new Error(`文集目录中没有对应的篇目：${path}`)
  }
}

export function manuscript(work: Entry) {
  const source = sources[sourcePath(work)]?.trim()
  if (!source) throw new Error(`《${work.title}》缺少正文`)
  return source.replace(/\r\n/g, '\n')
}

export function wordCount(works: Entry[]) {
  return works.reduce(
    (sum, work) => sum + (manuscript(work).match(/\p{Script=Han}|[A-Za-z0-9]+/gu)?.length ?? 0),
    0,
  )
}

export function excerpt(slug: string, quote: string) {
  const work = all.find((entry) => entry.slug === slug && entry.part === 'main')
  if (!work || !manuscript(work).includes(quote)) throw new Error(`请核对文集摘句：${slug}`)
  return { ...work, quote }
}

export function chapters(work: Entry, text: string) {
  if (work.kind !== 'suite' && work.kind !== 'group') return []
  const parts = text.split(/\n{2,}/)
  const numerals = [
    '一',
    '二',
    '三',
    '四',
    '五',
    '六',
    '七',
    '八',
    '九',
    '十',
    '十一',
    '十二',
    '十三',
  ]
  if (work.slug === 'wang-gong' && parts.length !== 13) {
    throw new Error(`请核对《${work.title}》的分段，每首之间需留空行`)
  }
  return parts.map((part, i) => {
    const lines = part.split('\n')
    const title = work.kind === 'suite' ? lines.shift()! : '其' + (numerals[i] ?? String(i + 1))
    return {
      id: `s${i + 1}`,
      title,
      lines: work.kind === 'suite' ? lines : part.split(/(?<=[。？])/u).filter(Boolean),
    }
  })
}
