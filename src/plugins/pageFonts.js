import { createHash } from 'node:crypto'
import { readFile, readdir, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Blob, Face } from 'harfbuzzjs'
import { parse } from 'parse5'
import subsetFont from 'subset-font'

const require = createRequire(import.meta.url)
const fontPackage = '@expo-google-fonts/noto-serif-sc'
const faces = [
  ['Regular', '400', '400Regular'],
  ['SemiBold', '600 900', '600SemiBold'],
]

// Entry pages stay small. Articles in the same section reuse one pair of fonts.
function groupFor(file) {
  const path = file.replaceAll('\\', '/').replace(/(^|\/)index\.html$/, '')
  if (!path.includes('/') || path.endsWith('/contents')) return '/' + path
  return path.split('/')[0]
}

function collect(node, chars) {
  if (['head', 'script', 'style', 'template', 'svg'].includes(node.nodeName)) return
  if (node.nodeName === '#text') {
    for (const ch of node.value) chars.add(ch)
  }
  for (const attr of node.attrs ?? []) {
    if (attr.name === 'placeholder') for (const ch of attr.value) chars.add(ch)
  }
  for (const child of node.childNodes ?? []) collect(child, chars)
}

async function loadFace([name, weight, variant]) {
  // Always start from the full face, never from a previous deployment's subset.
  const font = await readFile(
    require.resolve(`${fontPackage}/${variant}/NotoSerifSC_${variant}.ttf`),
  )
  const coverage = new Set(new Face(new Blob(font)).collectUnicodes())
  return { name, weight, font, coverage }
}

export const pageFonts = {
  name: 'page-fonts',
  hooks: {
    'astro:config:setup': ({ command, injectScript }) => {
      // Live edits can introduce characters that were absent at server start.
      if (command === 'dev') injectScript('page', "import '/src/styles/page-fonts-dev.css'")
    },
    'astro:build:done': async ({ dir }) => {
      const root = fileURLToPath(dir)
      const groups = new Map()
      for (const file of await readdir(root, { recursive: true })) {
        if (!file.endsWith('.html')) continue
        const html = await readFile(join(root, file), 'utf8')
        if (!html.includes('</head>')) continue
        const key = groupFor(file)
        if (!groups.has(key)) {
          // Also cover the client-rendered theme controls and changing counts.
          groups.set(key, { chars: new Set('0123456789浅色跟随系统深色'), files: [] })
        }
        const group = groups.get(key)
        collect(parse(html), group.chars)
        group.files.push(file)
      }

      const fonts = await Promise.all(faces.map(loadFace))
      for (const [key, { chars, files }] of groups) {
        const text = [...chars].sort().join('')
        let styles = ''
        let preload = ''
        for (const { name, weight, font, coverage } of fonts) {
          const missing = [...chars].filter(
            (ch) => /\p{Unified_Ideograph}/u.test(ch) && !coverage.has(ch.codePointAt(0)),
          )
          if (missing.length) throw new Error(`${key} 宋体 ${name} 缺字：${missing.join('')}`)
          const bytes = await subsetFont(font, text, { targetFormat: 'woff2' })
          const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 12)
          const path = `_astro/page-${name}.${hash}.woff2`
          await writeFile(join(root, path), bytes)
          styles += `@font-face{font-family:PageSubset;src:url("/${path}") format("woff2");font-weight:${weight};font-display:swap}`
          if (key === '/' && name === 'SemiBold') {
            preload = `<link rel="preload" as="font" type="font/woff2" crossorigin href="/${path}">`
          }
        }
        for (const file of files) {
          const dest = join(root, file)
          const html = await readFile(dest, 'utf8')
          await writeFile(
            dest,
            html.replace('</head>', `${preload}<style>${styles}</style></head>`),
          )
        }
      }
    },
  },
}
