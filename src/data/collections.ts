export const first = {
  label: '阑珊处',
  path: '/lanshan',
  folder: 'lanshan',
  description: '一杯为品 2017 至 2023 年的诗词、辞赋与微小说，另附徐陌筱的赠作。',
} as const

export const second = {
  label: '文集 02',
  path: '/collections/02',
  folder: 'volume-02',
  description: '一杯为品自 2025 年起的诗文。',
} as const

export type Book = typeof first | typeof second

// 各部分按这里的次序编排，保留不可考的原始日期。调整篇序不会改变网址。
type Manuscript = {
  slug: string
  title: string
  date: string
  hint?: string
  reprint?: boolean
  kind: 'verse' | 'shi' | 'ci' | 'prose' | 'fiction' | 'drama' | 'suite' | 'group'
}

export const sections = {
  preface: '卷首',
  main: '正编',
  unfinished: '未竟',
  playful: '戏作',
  gifts: '友人赠作',
} as const

export function section(book: Book, part: keyof typeof sections, manuscripts: Manuscript[]) {
  return manuscripts.map((work, i) => ({
    ...work,
    book,
    part,
    author: part === 'gifts' ? '徐陌筱' : '一杯为品',
    number: part === 'preface' ? '' : String(i + 1).padStart(2, '0'),
    href: part === 'playful' ? `${book.path}/playful/#${work.slug}` : `${book.path}/${work.slug}/`,
  }))
}
export type Entry = ReturnType<typeof section>[number]

export function dateLabel(date: string) {
  return date === '2018/9.??.??' ? '2018 或 2019 年' : date.split('.?')[0]
}
