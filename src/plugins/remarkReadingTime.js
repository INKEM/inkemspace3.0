import getReadingTime from 'reading-time'
import { toString } from 'mdast-util-to-string'
import { visit } from 'unist-util-visit'

// 作品按正文计数。只取可见文字，跳过图片说明、链接地址和整块代码。
export function countWorkWords(tree) {
  let total = 0
  visit(tree, ['text', 'inlineCode'], (node) => {
    total += node.value.match(/\p{Script=Han}|[A-Za-z0-9]+/gu)?.length ?? 0
  })
  return total
}

export function remarkReadingTime() {
  return function (tree, { data }) {
    const textOnPage = toString(tree)
    const readingTime = getReadingTime(textOnPage)
    data.astro.frontmatter.readingMinutes = readingTime.minutes
    data.astro.frontmatter.words = readingTime.words
    data.astro.frontmatter.workWords = countWorkWords(tree)
  }
}
