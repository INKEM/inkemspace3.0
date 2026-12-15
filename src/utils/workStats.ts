const counter = new Intl.NumberFormat('zh-CN')
export const formatWords = (words: number) => `${counter.format(words)} 字`
export const workSummary = (count: number, words: number) =>
  `${count} 篇作品 · ${formatWords(words)}`

export const readingMinutes = (words: number) => Math.max(1, Math.ceil(words / 300))
