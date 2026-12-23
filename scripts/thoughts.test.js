import test from 'node:test'
import assert from 'node:assert/strict'
import { indexThoughts, inAtlas } from '../src/utils/thoughts.js'
import { fields, trails } from '../src/data/thoughts.js'
import { remarkThoughts } from '../src/plugins/remarkThoughts.js'
const note = (slug, series = '杂记') => ({ slug, data: { series } })
test('草稿与指定作品不入图', () => {
  assert.equal(inAtlas(note('3')), false)
  assert.equal(inAtlas({ slug: 'q', data: { draft: true } }), false)
  assert.equal(inAtlas(note('other')), true)
})
test('关系两端必须存在、标识唯一', () => {
  const ids = fields.flatMap((f) => f.entries.map(([id]) => id))
  assert.equal(ids.length, new Set(ids).size)
  for (const [a, b, why] of trails) assert.ok(ids.includes(a) && ids.includes(b) && a !== b && why)
})
test('原文失效时不展示提炼或悬空连线', () => {
  const w = {
    note: note('new'),
    serial: '112',
    paragraphs: [{ id: 'p', text: '先去地上站起来。' }],
  }
  assert.equal(indexThoughts([w]).length, 0)
  w.paragraphs[0].text = '为什么知识积累得越多，我越难以表达？'
  const [idea] = indexThoughts([w])
  assert.equal(idea.kind, '原文线索')
  assert.equal(idea.title, w.paragraphs[0].text)
  assert.equal(indexThoughts([{ ...w, note: note('story', '迷思') }]).length, 0)
})
test('列表锚点在 li 上，跳过引文与剧透', () => {
  const p = { type: 'paragraph', children: [{ type: 'text', value: '测试段落' }] }
  const item = { type: 'listItem', children: [p] }
  const file = { path: '/src/content/notes/test.md', data: { astro: { frontmatter: {} } } }
  remarkThoughts()(
    {
      children: [
        { type: 'blockquote', children: [p] },
        { type: 'list', children: [item] },
        { type: 'paragraph', children: [{ type: 'spoiler' }] },
      ],
    },
    file,
  )
  const paragraphs = file.data.astro.frontmatter.thoughtParagraphs
  assert.equal(paragraphs.length, 1)
  assert.equal(item.data.hProperties.id, paragraphs[0].id)
})

test('同一篇保留多个认知落点，原文变化后双向联系同步撤下', () => {
  const work = { note: note('reflections-at-twenty'), serial: '004', paragraphs: [] }
  const texts = fields.flatMap((f) =>
    f.entries.filter((e) => e[1] === work.note.slug).flatMap((e) => e.slice(4)),
  )
  work.paragraphs = texts.map((text, i) => ({ id: 'p' + i, text }))
  const all = indexThoughts([work])
  assert.ok(all.find((i) => i.id === 'boredom').sources.length >= 2)
  assert.ok(all.find((i) => i.id === 'purpose').related.some((r) => r.target.id === 'binary'))
  work.paragraphs = work.paragraphs.filter((p) => !p.text.includes('社会'))
  const less = indexThoughts([work])
  assert.ok(!less.some((i) => i.id === 'binary'))
  assert.ok(!less.find((i) => i.id === 'purpose').related.some((r) => r.target.id === 'binary'))
})

import { arrangeThoughts } from '../src/utils/thoughtLayout.js'
import { inscriptions } from '../src/data/thoughts.js'

test('版面只依赖有效关系和作品发表顺序，重建不漂移', () => {
  const first = { serial: '010', date: '2026.09.20' }
  const second = { serial: '012', date: '2026.10.21' }
  const ideas = [
    { id: 'a', work: first },
    { id: 'b', work: second },
    { id: 'c', work: second },
  ]
  const edges = [
    ['a', 'b', '说明'],
    ['b', 'c', '另一个角度'],
    ['deleted', 'a', '已失效'],
  ]
  const graph = arrangeThoughts(ideas, [second, first], edges)
  assert.deepEqual(graph.edges, edges.slice(0, 2))
  assert.deepEqual(
    graph,
    arrangeThoughts(ideas.map((i) => ({ ...i, group: 10 })).reverse(), [first, second], edges),
  )
  assert.deepEqual(Object.keys(graph.positions), ['a', 'b', 'c'])
  for (const [x, y] of Object.values(graph.positions))
    assert.ok(x > 0 && x < 1176 && y > 0 && y < 550)
  assert.deepEqual(arrangeThoughts([], [], edges), { positions: {}, edges: [] })
})

test('图中题字与精读索引一一对应，关系两端不得重复', () => {
  const ids = fields.flatMap((f) => f.entries.map(([id]) => id))
  assert.deepEqual(Object.keys(inscriptions).sort(), ids.sort())
  assert.ok(Object.values(inscriptions).every((s) => s.length > 0 && s.length <= 12))
  assert.equal(new Set(trails.map(([a, b]) => [a, b].sort().join(':'))).size, trails.length)
})

test('新作线索可独立入图，危险标识或重复节点阻止构建', () => {
  const work = {
    note: note('new'),
    serial: '112',
    date: '2026.11.18',
    paragraphs: [{ id: 'passage-fea', text: '为什么知识积累得越多，我越难以表达？' }],
  }
  const ideas = indexThoughts([work])
  const { positions, edges } = arrangeThoughts(ideas, [work], trails)
  assert.deepEqual(Object.keys(positions), ['line-112-passage-fea'])
  assert.deepEqual(edges, [])
  for (const bad of [[...ideas, ...ideas], [{ id: 'a"b', work }]]) {
    assert.throws(() => arrangeThoughts(bad, [work], trails), /标识/)
  }
})

test('科研与大创纪实保留作品入口，技术问句不自动补成节点', () => {
  const paragraphs = [{ id: 'p', text: '为什么电机在相同的指令下会突然停止？' }]
  const project = { note: note('amphibious-robot-project'), serial: '002', paragraphs }
  const research = {
    note: { slug: 'research', data: { tags: ['科研'] } },
    serial: '018',
    paragraphs,
  }
  assert.ok(inAtlas(project.note) && inAtlas(research.note))
  assert.deepEqual(indexThoughts([project, research]), [])
  assert.equal(indexThoughts([{ ...research, note: note('new') }]).length, 1)
  const entries = fields.flatMap((field) => field.entries).filter(([, slug]) => slug === '5')
  const article = {
    note: { slug: '5', data: { tags: ['科研'] } },
    serial: '009',
    paragraphs: entries.flatMap((entry) => entry.slice(4)).map((text) => ({ text })),
  }
  const ids = indexThoughts([article]).map((idea) => idea.id)
  assert.ok(ids.includes('scale') && ids.includes('agent'))
  assert.ok(!ids.includes('test'))
})
