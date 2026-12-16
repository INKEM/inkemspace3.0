import { readdir, readFile } from 'node:fs/promises'
import { resolve, sep } from 'node:path'

export async function readPages(root) {
  const pages = {}
  for (const file of await readdir(root, { recursive: true })) {
    if (!file.endsWith('index.html')) continue
    const html = await readFile(resolve(root, file), 'utf8')
    const data = html.match(/data-comment-page="([^"]+)"/)
    if (!data) continue
    const [id, title] = JSON.parse(decodeURIComponent(data[1]))
    if (pages[id]) throw Error('重复留言区 ' + id)
    pages[id] = {
      title,
      path:
        '/' +
        file
          .replace(/index\.html$/, '')
          .split(sep)
          .map(encodeURIComponent)
          .join('/'),
    }
  }
  if (!Object.keys(pages).length) throw Error('请先运行 站点构建')
  return pages
}
