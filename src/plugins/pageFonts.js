import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { parse } from 'parse5'
import subsetFont from 'subset-font'

// Collect decoded text nodes, excluding bundled scripts, styles and island metadata.
function textContent(node) {
  if (node.nodeName === '#text') return node.value
  if (['head', 'script', 'style', 'template'].includes(node.nodeName)) return ''
  return node.childNodes?.map(textContent).join('') ?? ''
}

const faces = [
  ['Regular', '400'],
  ['SemiBold', '600 900'],
]

export const pageFonts = {
  name: 'page-fonts',
  hooks: {
    'astro:build:done': async ({ dir, pages }) => {
      const fonts = await Promise.all(
        faces.map(([name]) => readFile(new URL(`../assets/page/${name}.woff2`, import.meta.url))),
      )
      // Short entry pages benefit from small subsets. Longer articles share the cached fonts.
      for (const { pathname } of pages) {
        const slug = pathname.replace(/^\/|\/$/g, '')
        if (!['', 'notes', 'about'].includes(slug)) continue
        const route = slug ? `${slug}/` : ''
        const file = new URL(`${route}index.html`, dir)
        const html = await readFile(file, 'utf8')
        const text = textContent(parse(html)) + '0123456789浅色跟随系统深色'
        const chars = [...new Set(text)].sort().join('')
        let styles = ':root{--page-font:PageSubset}'
        let preload = ''
        for (const [i, [name, weight]] of faces.entries()) {
          const bytes = await subsetFont(fonts[i], chars, { targetFormat: 'woff2' })
          const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 12)
          const path = `_astro/page-${name}.${hash}.woff2`
          await writeFile(new URL(path, dir), bytes)
          styles += `@font-face{font-family:PageSubset;src:url("/${path}") format("woff2");font-weight:${weight};font-display:swap}`
          if (!route && name === 'SemiBold') {
            preload = `<link rel="preload" as="font" type="font/woff2" crossorigin href="/${path}">`
          }
        }
        await writeFile(file, html.replace('</head>', `${preload}<style>${styles}</style></head>`))
      }
    },
  },
}
