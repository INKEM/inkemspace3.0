import { readPages } from './pages.js'
import { build } from 'esbuild'
import { mkdir, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
process.chdir(fileURLToPath(new URL('.', import.meta.url)))
const pages = await readPages('../dist')
const dir = 'generated/'
await mkdir(dir, { recursive: true })
const q = (s) => "'" + s.replaceAll("'", "''") + "'"
const sql = Object.entries(pages)
  .map(
    ([id, { title, path }]) =>
      'INSERT INTO threads(id,title,path) VALUES(' +
      [id, title, path].map(q).join(',') +
      ') ON CONFLICT(id) DO UPDATE SET title=excluded.title,path=excluded.path;',
  )
  .join('\n')
const { outputFiles } = await build({
  absWorkingDir: process.cwd(),
  entryPoints: ['admin.tsx'],
  bundle: true,
  write: false,
  outdir: dir,
  minify: true,
  jsx: 'automatic',
  tsconfig: '../tsconfig.json',
  define: {
    'import.meta.env.PUBLIC_LOCAL_COMMENTS': '"0"',
    'process.env.NODE_ENV': '"production"',
  },
})
const get = (ext) => outputFiles.find((f) => f.path.endsWith(ext)).text
const css = `:root{--paper:#fcfaf5;--ink:#201e19;--red:#b72e1b;--sub:#706b61;--deep:#8e1b0b;--rule:#d9d3c9;--shade:#f4efe6;--sans:system-ui,sans-serif;--serif:'Noto Serif CJK SC','Songti SC',serif;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--paper:#101010;--ink:#f1f1f1;--red:#ff5353;--sub:#bbb;--deep:#ff8585;--rule:#484848;--shade:#1a1a1a}}
*{box-sizing:border-box}body{background:var(--paper);color:var(--ink);margin:0}h1,h2{margin:0}a{text-decoration:none}:focus-visible{outline:2px solid var(--red);outline-offset:4px}`
const html =
  '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>一杯为品</title><style>' +
  css +
  get('.css') +
  '</style><main id="app"></main><script nonce="__NONCE__">' +
  get('.js').replaceAll('</script', '<\\/script') +
  '</script></html>'
await writeFile(dir + 'pages.sql', sql)
await writeFile(
  dir + 'bundle.js',
  'export const pages=' +
    JSON.stringify(pages) +
    ';\nexport const template=' +
    JSON.stringify(html),
)
console.log(Object.keys(pages).length + ' 个留言区，已生成页面登记表及后台。')
