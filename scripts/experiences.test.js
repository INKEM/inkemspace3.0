import test from 'node:test'
import assert from 'node:assert/strict'
import { projectX, zoomFrame } from '../src/utils/experienceChart.js'
import { epochs, memories, threads } from '../src/data/experiences.js'
import { indexExperiences, timeline } from '../src/utils/experiences.js'

const events = timeline()
const byId = new Map(events.map((e) => [e.id, e]))

test('每段经历恰好入谱一次，时期入口与另见均可到达', () => {
  const ids = memories.map((e) => e.id)
  assert.equal(new Set(ids).size, ids.length)
  assert.deepEqual(events.map((e) => e.id).sort(), [...ids].sort())
  const slots = epochs.flatMap((g) => g.slots.flatMap(([, ...items]) => items))
  assert.deepEqual(slots, ids)
  for (const g of epochs) assert.equal(byId.get(g.start)?.epoch, g.id, g.start)
  for (const { id, also = [], sources } of memories) {
    assert.ok(
      sources.length && sources.every(([slug, cue]) => slug && slug !== '3' && cue.trim()),
      id,
    )
    for (const other of also) assert.ok(other !== id && byId.has(other), id + ' → ' + other)
  }
})

test('时期与相对时间保留原有精度，不从发文日或参照日补出发生日', () => {
  for (const { id, when, kind } of memories) {
    const event = byId.get(id)
    assert.ok(when && ['date', 'period', 'relative'].includes(kind), id)
    assert.equal(event.when, when, id)
    assert.equal(event.kind, kind, id)
  }
  for (const id of ['desk', 'gymtime', 'piece', 'commute']) {
    assert.equal(byId.get(id)?.kind, 'period', id)
    assert.doesNotMatch(byId.get(id).when, /\d+\s*月\s*\d+\s*[日号]|\d{4}[-./]\d+[-./]\d+/, id)
  }
  for (const id of ['email', 'morning', 'device', 'shoot', 'camera', 'counsel']) {
    assert.equal(byId.get(id)?.kind, 'relative', id)
  }
})

test('关键经历在对应线索上交汇，同一线索可以跨越多个时期', () => {
  for (const [id, ...paths] of [
    ['piano', 'play', 'wait'],
    ['twohours', 'play', 'exercise'],
    ['many', 'play', 'write', 'support', 'movie', 'poetry'],
    ['walkback', 'movie', 'research'],
    ['inverse', 'project', 'write'],
    ['meeting', 'research', 'write'],
    ['commute', 'w', 'seat'],
    ['visit', 'seat', 'support'],
    ['film', 'movie'],
    ['device', 'movie'],
    ['shoot', 'movie'],
    ['camera', 'movie'],
    ['appointment', 'support'],
    ['counsel', 'support'],
  ]) {
    for (const path of paths) assert.ok(byId.get(id)?.paths.includes(path), id + ' / ' + path)
  }
})

test('线索标识唯一，每条手写线路都指向已有经历', () => {
  assert.equal(new Set(threads.map((t) => t.id)).size, threads.length)
  for (const { id, sequence } of threads) {
    assert.ok(sequence.length > 1, id)
    const positions = sequence.map((key) => events.findIndex((e) => e.id === key))
    assert.ok(
      positions.every((v, i) => i === 0 || v > positions[i - 1]),
      id + ' 线索次序与年谱不符',
    )
    for (const item of sequence) assert.ok(byId.get(item)?.paths.includes(id), id + ' / ' + item)
  }
})

const work = {
  note: { slug: 'story' },
  url: '/notes/story/',
  date: '2026.03.27',
  paragraphs: [
    { id: 'p1', text: '上午去练琴，下午写文章。' },
    { id: 'p2', text: '第二天上午去上课。' },
  ],
}
const record = { id: 'practice', kind: 'relative', when: '次日上午' }
const locate = (...cues) =>
  indexExperiences([work], [{ ...record, sources: cues.map((cue) => ['story', cue]) }])

test('同篇不同段分别定位，同段多个定位词只返回一次', () => {
  const [item] = locate('练琴', '写文章', '去上课')
  assert.equal(item.when, record.when)
  assert.deepEqual(item.references.map((r) => r.url).sort(), [
    '/notes/story/#p1',
    '/notes/story/#p2',
  ])
  assert.ok(item.references.every((r) => r.date === work.date))
})

test('无来源、原文失效、定位歧义或经历重名均拒绝生成索引', () => {
  assert.throws(() => locate())
  assert.throws(() => locate('练琴', '已删去的原句'))
  assert.throws(() => locate('上午'))
  const entry = { ...record, sources: [['story', '练琴']] }
  assert.throws(() => indexExperiences([], [entry]))
  assert.throws(() => indexExperiences([work], [entry, entry]))
})

test('横轴缩放以指针为中心，往返不改变所指的经历', () => {
  const frame = { base: 5210, width: 5210, left: 2013 }
  const x = 317
  const next = zoomFrame(frame, 1280, 6720, x)
  assert.equal(projectX(frame.left + x, frame.width, next.width) - next.left, x)
  const back = zoomFrame(next, 1280, frame.width, x)
  assert.ok(Math.abs(back.left - frame.left) < 1e-8)
})
test('全图和横轴两端限制在可见范围内', () => {
  const frame = { base: 1100, width: 2200, left: 1800 }
  const end = zoomFrame(frame, 400, 9900, 400)
  assert.equal(end.width, frame.base * 4)
  assert.equal(end.width - end.left, 400)
  const fit = zoomFrame(frame, 400, 1, 220)
  assert.equal(fit.width, 400)
  assert.equal(fit.left, 0)
  assert.equal(zoomFrame({ ...frame, left: 0 }, 400, 2600, 0).left, 0)
})
