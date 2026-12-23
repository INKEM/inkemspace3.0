import { createHash } from 'node:crypto'
import { toString } from 'mdast-util-to-string'

// 只摘作品正文。整段引文、隐藏文字、图片、脚注、代码和嵌入内容不参与选句。
function isProse(node) {
  if (node.type === 'text') return true
  return (
    ['paragraph', 'strong', 'emphasis', 'link', 'delete'].includes(node.type) &&
    node.children.every(isProse)
  )
}

export function remarkThoughts() {
  return (tree, file) => {
    if (!file.path?.replaceAll('\\', '/').includes('/content/notes/')) return
    const paragraphs = []
    const seen = new Set()
    // 紧凑列表不输出 p 标签，锚点要挂在 li 上。
    for (const block of tree.children.flatMap((b) => (b.type === 'list' ? b.children : [b]))) {
      const node = block.type === 'listItem' ? block.children[0] : block
      if (node?.type !== 'paragraph' || !isProse(node)) continue
      const text = toString(node).replace(/\s+/g, ' ').trim()
      if (!text || seen.has(text)) continue
      seen.add(text)
      // 以原文为锚点，调整段落顺序后仍能回到同一处。
      const id = 'passage-' + createHash('sha256').update(text).digest('hex').slice(0, 12)
      block.data ??= {}
      block.data.hProperties ??= {}
      block.data.hProperties.id ??= id
      paragraphs.push({ id: block.data.hProperties.id, text })
    }
    file.data.astro.frontmatter.thoughtParagraphs = paragraphs
  }
}
