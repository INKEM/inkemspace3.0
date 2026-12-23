import { surveyTerrain } from './terrain'
import { getDefaultStore } from 'jotai/vanilla'
import { themeAtom } from '@/store/theme'
import { changePageTheme } from '@/utils/theme'

// 正文只渲染一次，旁注复制已转义的文章节点。SVG 里的题字单独转义。
const $ = (selector) => document.querySelector(selector)
const root = document.documentElement,
  atlas = $('#map'),
  detail = $('#detail'),
  reader = $('#reading'),
  years = $('#years')
const { positions, edges } = JSON.parse(atlas.dataset.layout)
const n = Object.create(null)
for (const entry of years.querySelectorAll('[data-idea]')) {
  n[entry.dataset.idea] = {
    entry,
    short: entry.dataset.short,
    title: entry.querySelector('h3 a').textContent.trim(),
    k: entry.dataset.kind,
  }
}
const escapeText = (s) =>
  s
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')

const W = 1440,
  H = 620,
  TAU = Math.PI * 2,
  { abs, min, max, sin, cos, sqrt, round, hypot, exp } = Math
let dark, paper, red, ink, gold, leaf
function color() {
  dark = document.documentElement.dataset.theme === 'dark'
  paper = dark ? '#111517' : '#fcfaf5'
  red = dark ? '#ff876e' : '#ac3021'
  ink = dark ? '#f6efdf' : '#272722'
  gold = dark ? '#a59986' : '#8c785f'
  leaf = dark ? '#b1b5ac' : '#505a51'
  $('#night').setAttribute('aria-pressed', dark)
}
const F = (s, x, y, z = 1, a = 0) =>
  '<g transform="translate(' + x + ' ' + y + ') rotate(' + a + ') scale(' + z + ')">' + s + '</g>'
const path = (d, fill = 'none', stroke = 'none', w = 1, o = 1, ex = '') =>
  '<path d="' +
  d +
  '" fill="' +
  fill +
  '" stroke="' +
  stroke +
  '" stroke-width="' +
  w +
  '" opacity="' +
  o +
  '" stroke-linejoin="round" stroke-linecap="round" ' +
  ex +
  '/>'
const dot = (x, y, r, fill, stroke = 'none', w = 1, o = 1) =>
  '<circle cx="' +
  x +
  '" cy="' +
  y +
  '" r="' +
  r +
  '" fill="' +
  fill +
  '" stroke="' +
  stroke +
  '" stroke-width="' +
  w +
  '" opacity="' +
  o +
  '"/>'
const rect = (x, y, w, h, f, s = 'none', l = 1, o = 1) =>
  '<rect x="' +
  x +
  '" y="' +
  y +
  '" width="' +
  w +
  '" height="' +
  h +
  '" fill="' +
  f +
  '" stroke="' +
  s +
  '" stroke-width="' +
  l +
  '" opacity="' +
  o +
  '"/>'
const fillText = (x, y, s, size, col, o = 1, extra = '') =>
  '<text x="' +
  x +
  '" y="' +
  y +
  '" fill="' +
  col +
  '" font-size="' +
  size +
  '" text-anchor="middle" dominant-baseline="central" opacity="' +
  o +
  '" ' +
  extra +
  '>' +
  s +
  '</text>'
const clamp = (v, l, h) => max(l, min(h, v)),
  dist = (a, b) => hypot(a.x - b.x, a.y - b.y)
const key = (a, b) => [a, b].sort().join(':')
let segments = []
const at = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t })
const pt = (p) => p.x.toFixed(2) + ' ' + p.y.toFixed(2)
function geometry() {
  segments = edges.map(([a, b, why]) => {
    const id = key(a, b),
      p = lookup[a],
      q = lookup[b]
    let bend = p.links.length > q.links.length ? 1 : -1
    const control = (a, b, side) => {
      let neighbors = a.links.map(([k]) => lookup[k]).filter((z) => z !== b)
      let len = dist(a, b),
        dir = { x: b.x - a.x, y: b.y - a.y }
      if (neighbors.length) {
        let r = neighbors.sort((u, v) => dist(v, b) - dist(u, b))[0]
        let w = len / (dist(b, r) || 1)
        dir = { x: (b.x - r.x) * w, y: (b.y - r.y) * w }
      }
      let k = 0.094
      return { x: a.x + dir.x * 0.32 - dir.y * k * side, y: a.y + dir.y * 0.32 + dir.x * k * side }
    }
    let u = control(p, q, bend),
      v = control(q, p, bend)
    let sample = (t) => {
      let s = 1 - t
      return {
        x: p.x * s ** 3 + 3 * u.x * s * s * t + 3 * v.x * s * t * t + q.x * t ** 3,
        y: p.y * s ** 3 + 3 * u.y * s * s * t + 3 * v.y * s * t * t + q.y * t ** 3,
      }
    }
    return { a, b, p, q, u, v, id, why, sample }
  })
}
function border() {
  const l = bounds.l,
    t = bounds.t,
    w = sw - 2 * l,
    h = sh - 2 * t,
    g = 6
  const k = clamp(min(sw, sh) / 620, 0.48, 1)
  let s =
    rect(l - g, t - g, w + 2 * g, h + 2 * g, 'none', gold, 1.2) +
    rect(l, t, w, h, 'none', gold, 0.8)
  for (let i = 0; i < 2; i++)
    for (let j = 0; j < 2; j++) {
      s +=
        '<g transform="translate(' +
        (i ? l + w : l) +
        ' ' +
        (j ? t + h : t) +
        ') scale(' +
        (i ? -k : k) +
        ' ' +
        (j ? -k : k) +
        ')">' +
        path('M0 42H12V13H30V30H0M42 0V12H30V0', 'none', gold, 1.3) +
        '</g>'
    }
  return '<g transform="scale(' + 1 / ux + ' ' + 1 / uy + ')">' + s + '</g>'
}
function grid() {
  let s = ''
  const cell = clamp(sw / 21, 40, 80),
    cols = round((portrait ? 574 * uy : 1332 * ux) / cell),
    rows = round((portrait ? 1332 * ux : 574 * uy) / cell)
  for (let x = 1; x < cols; x++)
    s += path(
      'M' + (54 + (1332 * x) / cols) + ' 23v574',
      'none',
      gold,
      0.77,
      dark ? 0.21 : 0.23,
      'vector-effect="non-scaling-stroke"',
    )
  for (let y = 1; y < rows; y++)
    s += path(
      'M54 ' + (23 + (574 * y) / rows) + 'h1332',
      'none',
      gold,
      0.77,
      dark ? 0.21 : 0.23,
      'vector-effect="non-scaling-stroke"',
    )
  return s
}
function compass() {
  let s = dot(0, 0, 30, 'none', gold) + dot(0, 0, 24, 'none', gold, 0.7)
  for (let i = 0; i < 4; i++)
    s += F(path('M0 -26L5 0H-5Z', 'none', gold, 1) + path('M0 -26V0H5Z', gold), 0, 0, 1, 90 * i)
  s +=
    dot(0, 0, 4, paper, gold) +
    fillText(0, -41, '北', 14, ink) +
    fillText(0, 41, '南', 14, ink) +
    fillText(42, 0, '东', 14, ink) +
    fillText(-42, 0, '西', 14, ink)
  return s
}
function glyph(p, hot, main, lit) {
  let r = main ? 6 : p.links.length >= 3 ? 5 : lit ? 4 : 3.2,
    col = hot || p.links.length >= 3 ? red : ink
  if (p.links.length < 2) return dot(p.x, p.y, r, paper, col, 1.6)
  let s =
    rect(p.x - r, p.y - r, 2 * r, 2 * r, paper, col, 1.5) +
    rect(p.x - r + 2.7, p.y - r + 2.7, 2 * r - 5.4, 2 * r - 5.4, col)
  if (p.links.length > 2)
    s = rect(p.x - r - 3, p.y - r - 3, 2 * r + 6, 2 * r + 6, paper, col, 0.94) + s
  return s
}

let points = [],
  lookup = {},
  fixed = '',
  hover = ''
const art = document.querySelector('#art'),
  marks = document.querySelector('#marks'),
  words = document.querySelector('#words')
const canvas = $('#sheet'),
  out = $('#read')
function rebuild() {
  const frame = positions
  lookup = {}
  points = Object.entries(frame).map(([id, [x, y]]) => {
    let sx = 1.01,
      sy = 0.845
    let p = { id, x: 720 + (x - 588) * sx, y: 310 + (y - 275) * sy, links: [], weight: 0 }
    lookup[id] = p
    return p
  })
  for (let [a, b, reason] of edges) {
    lookup[a].links.push([b, reason])
    lookup[b].links.push([a, reason])
  }
  for (let p of points) {
    p.weight = p.links.length + 0.14 * p.links.reduce((s, [id]) => s + lookup[id].links.length, 0)
  }
  points.sort((a, b) => b.weight - a.weight)
  geometry()
  rankPlaces()
  hover = ''
}

// 以舆图坐标保存视点，屏幕坐标排字。缩放只改变相机与细节，不重跑关系布局。
let sw,
  sh,
  ux,
  uy,
  bounds,
  cameraRequest = 0
let z = 1,
  cx = 720,
  cy = 310,
  maxZoom
let inspected = '',
  trail = '',
  priorities = [],
  lastPosition = new Map()
const ease = (a, b, x) => {
  let k = clamp((x - a) / (b - a), 0, 1)
  return k * k * (3 - 2 * k)
}
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches
// 手机纵向持握时把整幅图顺转九十度，题字、地标与操作坐标分别按屏幕计算。
const turnRatio = 1332 / 574
let portrait = false
function offset(dx, dy, scale = z) {
  const x = dx / (ux * scale),
    y = dy / (uy * scale)
  return portrait ? { x: y * turnRatio, y: -x / turnRatio } : { x, y }
}
function worldAt(x, y) {
  const d = offset(x - sw / 2, y - sh / 2)
  return { x: cx + d.x, y: cy + d.y }
}
function atScreen(p) {
  const dx = p.x - cx,
    dy = p.y - cy
  return {
    x: sw / 2 + (portrait ? -dy * turnRatio : dx) * ux * z,
    y: sh / 2 + (portrait ? dx / turnRatio : dy) * uy * z,
  }
}
function resize() {
  portrait = matchMedia('(max-width:820px) and (orientation:portrait)').matches
  sw = canvas.clientWidth
  sh = canvas.clientHeight
  ux = sw / W
  uy = sh / H
  bounds = { l: 54 * ux, t: 23 * uy, r: sw - 54 * ux, b: sh - 23 * uy }
  maxZoom = clamp((7 * W) / window.innerWidth, 7, 16)
  for (let el of [marks, words]) el.setAttribute('viewBox', '0 0 ' + sw + ' ' + sh)
}
function clampView() {
  z = clamp(z, 1, maxZoom)
  let mx = 666 * (1 - 1 / z),
    my = 287 * (1 - 1 / z)
  cx = clamp(cx, 720 - mx, 720 + mx)
  cy = clamp(cy, 310 - my, 310 + my)
}
function rankPlaces() {
  priorities = []
  let left = points.slice()
  while (left.length) {
    let best,
      score = -1
    for (let p of left) {
      let r = min(240, ...priorities.map((q) => dist(q, p)))
      let value =
        (p.weight +
          1 +
          (n[p.id].k === '区分' ? 1 : 0) +
          (p.links.length >= 3 ? 0.22 * n[p.id].short.length : 0)) *
        (0.27 + 0.73 * min(1, r / 180))
      if (value > score) {
        best = p
        score = value
      }
    }
    best.rank = priorities.length
    priorities.push(best)
    left.splice(left.indexOf(best), 1)
  }
  lastPosition.clear()
}

const overlap = (a, b, pad) =>
  abs(a.x - b.x) < (a.w + b.w) * 0.5 + pad && abs(a.y - b.y) < (a.h + b.h) * 0.5 + pad
const inside = (b, gap = 10) =>
  b.x - b.w / 2 > bounds.l + gap &&
  b.x + b.w / 2 < bounds.r - gap &&
  b.y - b.h / 2 > bounds.t + gap &&
  b.y + b.h / 2 < bounds.b - gap
const intersects = (p, margin) =>
  p.x > bounds.l - margin &&
  p.y > bounds.t - margin &&
  p.x < bounds.r + margin &&
  p.y < bounds.b + margin
function curve(r) {
  return (
    'M' +
    pt(atScreen(r.p)) +
    'C' +
    pt(atScreen(r.u)) +
    ' ' +
    pt(atScreen(r.v)) +
    ' ' +
    pt(atScreen(r.q))
  )
}
function layout() {
  const target = inspected
  const selected = target ? new Set(target.split(':')) : new Set([fixed || hover].filter(Boolean))
  const related = new Set()
  for (let id of selected)
    if (lookup[id] && !target) for (let [other] of lookup[id].links) related.add(other)
  const small = sw < 680
  const live = priorities
    .map((p) => ({
      ...atScreen(p),
      p,
      id: p.id,
      hot: selected.has(p.id),
      neighbor: related.has(p.id),
    }))
    .filter((p) => intersects(p, 20))
  const compassSize = small || portrait ? 0 : clamp(ux, 0.65, 1)
  const compassPos = {
    x: bounds.r - 69 * compassSize,
    y: bounds.t + 68 * compassSize,
    w: 102 * compassSize,
    h: 102 * compassSize,
  }
  const blocks = live.map((v) => ({
      ...v,
      w: small && z < 2 ? 9 : 16,
      h: small && z < 2 ? 9 : 17,
    })),
    res = [],
    samples = []
  if (compassSize) blocks.push(compassPos)
  const roads = []
  for (let r of segments) {
    const p = atScreen(r.p),
      q = atScreen(r.q)
    if (
      max(p.x, q.x) < -60 ||
      min(p.x, q.x) > sw + 60 ||
      max(p.y, q.y) < -60 ||
      min(p.y, q.y) > sh + 60
    )
      continue
    let count = clamp(round(dist(p, q) / 17), 6, 30)
    for (let i = 1; i < count; i++) samples.push({ ...atScreen(r.sample(i / count)), w: 7, h: 7 })
    roads.push({
      r,
      d: curve(r),
      active: r.id === (target || trail) || (!target && [r.a, r.b].includes(fixed || hover)),
    })
  }
  let list = live.slice()
  if (inspected || fixed)
    list.sort(
      (a, b) =>
        Number(b.hot) - Number(a.hot) ||
        Number(b.neighbor) - Number(a.neighbor) ||
        a.p.rank - b.p.rank,
    )
  const limit = small ? (sh > 650 ? 6 : 4) : sw < 1000 ? 7 : 10

  const banks = waterPoints
    .map((p) => ({ ...atScreen(p), w: 10, h: 10 }))
    .filter((p) => intersects(p, 8))
  for (let v of list) {
    let { p, hot, neighbor, id } = v
    if (!intersects(v, -4)) continue
    // 随可用面积增加分批写入题字，已有题字优先保留原位。
    const onset = max(1, ((p.rank + 0.6) / limit) ** 0.6)
    const opacity = hot || neighbor || p.rank < limit ? 1 : ease(onset, onset * 1.16, z)
    if (opacity < 0.08) continue
    const old = lastPosition.get(id)
    if (old && !hot && !neighbor && z >= old.start - 0.09) {
      const hold = { ...old, opacity, x: v.x + old.dx, y: v.y + old.dy }
      if (inside(hold, 6) && !blocks.some((b) => overlap(hold, b, 5))) {
        if (hold.line)
          hold.line =
            'M' +
            pt(v) +
            ' L' +
            pt({
              x: clamp(v.x, hold.x - hold.w / 2, hold.x + hold.w / 2),
              y: clamp(v.y, hold.y - hold.h / 2, hold.y + hold.h / 2),
            })
        blocks.push(hold)
        res.push(hold)
        continue
      }
    }
    let major = p.links.length >= 3
    let sz = (small ? 13 : 17) + (major ? 2 : 0)
    let title = n[id].short,
      chosen = null,
      best = Infinity
    for (let vertical of [true, false]) {
      let h = vertical ? title.length * sz * 1.13 : sz * 1.28,
        w = vertical ? sz * 1.1 : title.length * sz * 1.07 + 2
      let X = w * 0.5 + 16,
        Y = h * 0.5 + 16
      let options = [
        [X, 0],
        [-X, 0],
        [0, -Y],
        [0, Y],
        [X, -h * 0.37],
        [-X, -h * 0.37],
        [X, h * 0.37],
        [-X, h * 0.37],
        [0.38 * w, -Y],
        [-0.38 * w, -Y],
        [0.38 * w, Y],
        [-0.38 * w, Y],
      ]
      for (let i = 0; i < options.length; i++) {
        const [a, b] = options[i],
          box = { x: v.x + a, y: v.y + b, w, h },
          code = String(vertical) + i
        if (
          !inside(box, small ? 6 : 12) ||
          blocks.some((q) => overlap(box, q, hot ? 3 : small ? 4 : 5))
        )
          continue
        let cost = (vertical ? 3 : 0) + (i >= 4 ? 1.35 : 0) + (old?.code === code ? -7 : 0)
        for (let s of samples) if (overlap(s, box, 1)) cost += 1.05
        for (let b of banks) if (overlap(b, box, 3)) cost += 1.55
        if (cost < best) {
          best = cost
          chosen = { ...box, code, vertical, sz, title, id, hot, neighbor, major, opacity }
        }
      }
    }
    if (!chosen && (hot || neighbor || p.rank < limit)) {
      const size = small ? 14 : 16
      for (let j = 0; j < 7 && !chosen; j++) {
        const vertical = j > 2,
          w = vertical ? size * 1.1 : title.length * size * 1.07 + 3,
          h = vertical ? size * title.length * 1.14 : size * 1.35
        for (let k of [-1, 1])
          for (let offset of [0, 23, -23, 49, -49, 73, -73, 93, -93]) {
            let dist = (vertical ? w : h) / 2 + 17 + (j % 3) * 17
            let b = {
              x: v.x + (vertical ? k * dist : offset),
              y: v.y + (vertical ? offset : k * dist),
              w,
              h,
            }
            if (!inside(b, 7) || blocks.some((q) => overlap(b, q, 3))) continue
            const linkX = clamp(v.x, b.x - w / 2, b.x + w / 2),
              linkY = clamp(v.y, b.y - h / 2, b.y + h / 2)
            if (hypot(linkX - v.x, linkY - v.y) > 77) continue
            chosen = {
              ...b,
              code: 'outer',
              vertical,
              sz: size,
              title,
              id,
              hot,
              neighbor,
              major,
              opacity,
              line: 'M' + pt(v) + ' L' + pt({ x: linkX, y: linkY }),
            }
            break
          }
      }
    }
    if (!chosen) continue
    blocks.push(chosen)
    res.push(chosen)
  }
  if (!hover && !trail && !fixed && !inspected)
    for (let q of res) {
      let v = atScreen(lookup[q.id])
      lastPosition.set(q.id, { ...q, start: q.start ?? z, dx: q.x - v.x, dy: q.y - v.y })
    }
  return { live, res, roads, compassSize, compassPos, blocks, samples, selected }
}
function lettering(q) {
  const { x, y, vertical, sz, title, hot, neighbor, major, opacity } = q
  const text = vertical
    ? [...title]
        .map(
          (ch, i) =>
            '<tspan x="' +
            x +
            '" y="' +
            (y + (i - (title.length - 1) * 0.5) * sz * 1.13) +
            '">' +
            escapeText(ch) +
            '</tspan>',
        )
        .join('')
    : escapeText(title)
  return fillText(
    x,
    y,
    text,
    sz,
    hot || neighbor ? red : ink,
    opacity,
    'font-weight="' + (hot || major ? 600 : 400) + '"',
  )
}

let openPlaces = [],
  waterPoints = [],
  channels = []
function riverbeds() {
  const blue = dark ? '#8caeac' : '#709296'
  let svg = ''
  for (let line of channels) {
    const length = [0]
    for (let i = 1; i < line.length; i++) length.push(length[i - 1] + dist(line[i], line[i - 1]))
    const end = (p) => p.x < 55 || p.y < 24 || p.x > 1385 || p.y > 596
    const first = end(line[0]),
      last = end(line.at(-1)),
      total = length.at(-1)
    let sides = [[], []]
    for (let [i, p] of line.entries()) {
      let a = line[max(0, i - 1)],
        b = line[min(i + 1, line.length - 1)],
        size = dist(a, b) || 1
      let width =
        (2.85 + 1.9 * ease(38, 76, p.room)) *
        (first ? 1 : ease(0, 87, length[i]) ** 0.43) *
        (last ? 1 : ease(0, 68, total - length[i]) ** 0.41)
      if (!first && !last) width *= 0.71 + 0.53 * ease(48, 74, p.room)
      for (let j = 0; j < 2; j++) {
        const q = (width * (2 * j - 1)) / size
        sides[j].push({ x: p.x + (a.y - b.y) * q, y: p.y + (b.x - a.x) * q })
      }
    }
    function bank(arr) {
      let d = ''
      for (let i = 1; i < arr.length - 1; i++)
        d += 'Q' + pt(arr[i]) + ' ' + pt(at(arr[i], arr[i + 1], 0.5))
      return d + 'L' + pt(arr.at(-1))
    }
    let [l, r] = sides
    r.reverse()
    let d = 'M' + pt(l[0]) + bank(l) + 'L' + pt(r[0]) + bank(r) + 'Z'
    svg += path(
      d,
      blue,
      blue,
      sw < 680 ? 0.65 : 0.95,
      1,
      'stroke-opacity=".62" fill-opacity=".2" vector-effect="non-scaling-stroke"',
    )
  }
  return svg
}
function artLayer() {
  const water = riverbeds()
  return (
    '<defs><clipPath id="bound"><rect x="54" y="23" width="1332" height="574"/></clipPath></defs><g clip-path="url(#bound)"><g id="world">' +
    grid() +
    water +
    '</g></g>' +
    border()
  )
}
function landscape() {
  const turn = portrait ? ' scale(' + turnRatio + ' ' + 1 / turnRatio + ') rotate(90)' : ''
  $('#world').setAttribute(
    'transform',
    'translate(720 310) scale(' + z + ')' + turn + ' translate(' + -cx + ' ' + -cy + ')',
  )
  $('#scale').textContent = z.toFixed(1) + '×'
  $('#minus').disabled = z <= 1
  $('#plus').disabled = z >= maxZoom
}
const groupOpacity = (s, o) => '<g opacity="' + o.toFixed(3) + '">' + s + '</g>'
function crest(x, y, size) {
  const peak = (u, v, s) =>
    F(
      path('M-24 0Q-15 -7 -8 -22Q-3 -34 2 -31Q6 -29 11 -17Q16 -8 24 0', paper, leaf, 1.55) +
        path('M-16 -2L-3 -26M-8 -4L-1 -16M6 -18L15 -4', 'none', leaf, 0.98),
      u,
      v,
      s,
    )
  return F(
    peak(-15, 2, 0.77) +
      peak(10, 6, 1.16) +
      peak(-8, 9, 0.62) +
      path('M-39 10H35M-23 15H19M-11 20H5', 'none', leaf, 1.1),
    x,
    y,
    size,
  )
}
function pines(x, y, size) {
  function pine(a, b, s) {
    return F(
      path(
        'M0 0V-35 M-15 -7Q-4 -14 0 -27Q6 -15 15 -8Q7 -9 0 -6Q-7 -9 -15 -7 M-10 -17Q-4 -23 0 -34Q3 -24 11 -17L0 -19Z',
        paper,
        leaf,
        1.45,
      ) + path('M0 -20V0', 'none', leaf, 1.55),
      a,
      b,
      s,
    )
  }
  return F(
    pine(-10, 8, 0.82) +
      pine(7, 8, 1.17) +
      pine(20, 10, 0.58) +
      path('M-28 10H31M-13 14H18', 'none', leaf, 1.15),
    x,
    y,
    size,
  )
}
function hall(type) {
  let a = path('M-23 0H23M-19 -3H19M-14 -4V-16M14 -4V-16M-9 -4V-16M9 -4V-16', 'none', ink, 1.4)
  let roof =
    path('M-24 -14Q-12 -15 -6 -26L6 -26Q13 -15 24 -14L18 -11H-18Z', paper, ink, 1.5) +
    path(
      'M-21 -14H21M-10 -27H10M-6 -24L-13 -14M6 -24L13 -14M-3 -24L-5 -14M3 -24L5 -14',
      'none',
      ink,
      1.2,
    )
  if (type === 1) return a + roof + rect(-5, -10, 10, 7, paper, ink, 1.1)
  if (type === 2)
    return (
      a +
      roof +
      F(roof, 0, -14, 0.7) +
      path('M0 -32V-39', 'none', ink, 1.6) +
      rect(-4, -10, 8, 7, red)
    )
  return path(
    'M-18 0H19M-11 0V-13H12V0M-5 0V-9H3V0M-18 -11L-6 -21H6L18 -11ZM-10 -12L-5 -19M10 -12L5 -19',
    paper,
    ink,
    1.4,
  )
}
function massif(p, v, k) {
  // 山形用同一组墨线符号组合，较大的空地允许多个错开的峰。
  let variant = round(p.x + p.y) % 3
  let s = ''
  if (p.r > 90) {
    let side = variant === 0 ? -1 : 1
    s += crest(26 * side, -5, 0.64)
    s += crest(-11 * side, 4, 1.03)
    s += path('M-41 25H22M35 19H48', 'none', leaf, 0.85)
  } else if (variant === 1) {
    s += crest(3, 0, 0.93) + pines(-30, 8, 0.42)
  } else s += crest(0, 0, 1)
  return F(s, v.x, v.y, k)
}
function adjustPeak(a, v, k, L, occupied) {
  // 只在最大空圆内部让位，山的归属不随缩放改变。优先沿先前的方向避让。
  const w = (a.r > 90 ? 108 : 89) * k,
    h = 57 * k
  const room = max(
    0,
    a.r * (portrait ? min(ux * turnRatio, uy / turnRatio) : min(ux, uy)) * z - hypot(w, h) * 0.5,
  )
  const valid = (b) =>
    inside(b, 9) &&
    !occupied.some((q) => overlap(q, b, 9)) &&
    !L.samples.some((q) => overlap(q, b, 7))
  function trial(dx, dy) {
    return { x: v.x + dx, y: v.y + dy, w, h }
  }
  if (!intersects(v, 105)) return null
  if (a.prefer) {
    let q = trial(a.prefer.x, a.prefer.y)
    if (valid(q)) return q
  }
  for (let r = 0; r <= min(76, room); r += 8)
    for (let i = 0; i < (r ? 16 : 1); i++) {
      let dx = r * cos((i * TAU) / 16),
        dy = r * sin((i * TAU) / 16),
        q = trial(dx, dy)
      if (!valid(q)) continue
      if (!fixed && !inspected && !hover && z === 1) a.prefer = { x: dx, y: dy }
      return q
    }
  return null
}
function landmarks(L) {
  let s = '',
    occupied = L.blocks.slice()
  const size = clamp(sqrt(ux * uy), 0.54, 1.08)
  for (let v of L.live) {
    const kind = v.p.links.length >= 3 ? 2 : v.p.links.length === 2 ? 1 : 0
    let alpha = kind === 2 ? ease(1.1, 2.1, z) : kind === 1 ? ease(1.8, 3.2, z) : ease(2.8, 4.4, z)
    if (!alpha) continue
    const u = (kind === 2 ? 0.81 : 0.69) * max(0.8, size),
      h = [21, 27, 39][kind] * u
    let box = { x: v.x, y: v.y - 10 - h / 2, w: 48 * u, h }
    if (
      !inside(box) ||
      occupied.some((q) => q.id !== v.id && overlap(q, box, 4)) ||
      L.res.some((q) => overlap(q, box, 3))
    ) {
      box.y = v.y + 10 + h / 2
      if (
        !inside(box) ||
        occupied.some((q) => q.id !== v.id && overlap(q, box, 4)) ||
        L.res.some((q) => overlap(q, box, 3))
      )
        continue
    }
    const active = v.hot || v.neighbor
    occupied.push(box)
    s += groupOpacity(F(hall(kind), v.x, box.y + h / 2, u), alpha * (active ? 1 : 0.87))
  }
  for (let [i, a] of openPlaces.entries()) {
    const v = atScreen(a),
      primary = a.r >= 65
    const alpha = primary
      ? 1 - ease(1.6, 3.6, z)
      : ease(1.22 + i * 0.04, 2.55 + i * 0.04, z) * (1 - ease(3.4, 5.5, z))
    if (alpha < 0.01) continue
    let k = size * clamp(a.r / 90, 0.64, 1.05)
    if (sw < 680) k *= 0.75
    const pos = adjustPeak(a, v, k, L, occupied)
    if (!pos) continue
    occupied.push(pos)
    s += groupOpacity(massif(a, pos, k), alpha * (primary ? 0.87 : 0.72))
  }
  return s
}

function draw() {
  clampView()
  landscape()
  let L = layout(),
    { live, res, roads, compassPos: C, compassSize: c } = L

  let names = new Map(res.map((q) => [q.id, q])),
    g = '',
    html = ''
  const clip = 'inset(' + bounds.t + 'px ' + bounds.l + 'px)'
  words.style.clipPath = marks.style.clipPath = clip
  for (let { r, d, active } of roads) {
    g += path(
      d,
      'none',
      active ? red : ink,
      active ? 1.85 : 1.04,
      active ? 0.97 : 0.67,
      active ? '' : 'stroke-dasharray="5 4"',
    )
    html += path(d, 'none', 'transparent', 14, 1, 'data-road="' + r.id + '"')
  }
  for (let q of res) if (q.line) g += path(q.line, 'none', gold, 1, q.opacity)
  g += landmarks(L)
  for (let { x, y, p, id, hot, neighbor } of live) {
    const q = names.get(id),
      lit = q && q.opacity > 0.45
    if (hot) g += dot(x, y, 13, 'none', red, 1.35)
    const ratio = sw < 640 ? 0.69 : p.links.length >= 3 ? 1 : 0.88
    g += F(glyph({ ...p, x: 0, y: 0 }, hot || neighbor, hot, lit), x, y, ratio)
    html +=
      '<g data-id="' +
      id +
      '" role="button" aria-label="' +
      escapeText(n[id].title) +
      '"><circle cx="' +
      x +
      '" cy="' +
      y +
      '" r="' +
      (sw < 650 ? 11 : 13) +
      '" fill="transparent"/>' +
      (q ? lettering(q) : '') +
      '</g>'
  }
  if (c) g += F(dot(0, 0, 53, paper, 'none', 1, 0.83) + compass(), C.x, C.y, c * 0.85)

  marks.innerHTML = g
  words.innerHTML = html
}
function clear() {
  fixed = inspected = hover = trail = ''
  readNode()
  present()
}
function frame(x, y, scale) {
  cx = x
  cy = y
  z = scale
  draw()
}
function fly(x, y, scale, time = 570) {
  cancelAnimationFrame(cameraRequest)
  const X = cx,
    Y = cy,
    Z = z,
    t0 = performance.now()
  scale = clamp(scale, 1, maxZoom)
  if (reduced()) return frame(x, y, scale)
  function move(now) {
    let t = ease(0, 1, (now - t0) / time)
    let a = Z * (scale / Z) ** t
    let q = abs(scale - Z) < 0.001 ? t : (1 - Z / a) / (1 - Z / scale)
    frame(X + (x - X) * q, Y + (y - Y) * q, a)
    if (t < 1) cameraRequest = requestAnimationFrame(move)
  }
  cameraRequest = requestAnimationFrame(move)
}
function zoomTo(scale, x = sw / 2, y = sh / 2, animate = false) {
  cancelAnimationFrame(cameraRequest)
  scale = clamp(scale, 1, maxZoom)
  const center = worldAt(x, y)
  const d = offset(x - sw / 2, y - sh / 2, scale),
    X = center.x - d.x,
    Y = center.y - d.y
  if (animate) fly(X, Y, scale, 350)
  else frame(X, Y, scale)
}
function select(id) {
  clear()
  if (!id) {
    draw()
    return
  }
  fixed = id
  readNode()
  draw()
  revealExcerpt()
  const p = lookup[id]
  if (!intersects(atScreen(p), -22)) fly(p.x, p.y, z)
}
function openLink(id) {
  clear()
  inspected = id
  present()
  draw()
  revealExcerpt()
}
function home() {
  clear()
  lastPosition.clear()
  fly(720, 310, 1)
}
const pointers = new Map()
let motion = null,
  tap = null,
  hoverRequest = 0
function local(e) {
  const r = canvas.getBoundingClientRect()
  return { x: e.clientX - r.left, y: e.clientY - r.top }
}
function gesture() {
  const [a, b] = pointers.values()
  if (!a) return null
  const mid = b ? at(a, b, 0.5) : a
  return { start: mid, span: b ? max(1, dist(a, b)) : 0, z, anchor: worldAt(mid.x, mid.y) }
}
canvas.onpointerdown = (e) => {
  if (e.button !== 0) return
  const a = local(e)
  cancelAnimationFrame(cameraRequest)
  cancelAnimationFrame(hoverRequest)
  pointers.set(e.pointerId, a)
  tap =
    pointers.size === 1
      ? { ...a, id: e.target.closest('[data-id]')?.dataset.id, road: e.target.dataset.road }
      : null
  canvas.setPointerCapture(e.pointerId)
  motion = gesture()
}
canvas.onpointermove = (e) => {
  if (!pointers.has(e.pointerId)) {
    if (e.pointerType !== 'mouse' || pointers.size || fixed || inspected) return
    const id = e.target.closest('[data-id]')?.dataset.id || '',
      road = e.target.dataset.road || ''
    cancelAnimationFrame(hoverRequest)
    if (id !== hover || trail !== road)
      hoverRequest = requestAnimationFrame(() => {
        hover = id
        trail = road
        draw()
      })
    return
  }
  const a = local(e)
  pointers.set(e.pointerId, a)
  if (tap && dist(tap, a) < 5) return
  tap = null
  hover = trail = ''
  canvas.classList.add('moving')
  const now = gesture()
  const scale = motion.span ? clamp((motion.z * now.span) / motion.span, 1, maxZoom) : motion.z
  const d = offset(now.start.x - sw / 2, now.start.y - sh / 2, scale)
  frame(motion.anchor.x - d.x, motion.anchor.y - d.y, scale)
}
function finish(e) {
  if (!pointers.delete(e.pointerId)) return
  motion = gesture()
  if (!pointers.size) {
    canvas.classList.remove('moving')
    if (e.type === 'pointerup' && tap) {
      if (tap.id) select(tap.id)
      else if (tap.road) openLink(tap.road)
      else select('')
    }
  }
  tap = null
}
canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = finish
canvas.onpointerleave = () => {
  cancelAnimationFrame(hoverRequest)
  if (hover || trail) {
    hover = trail = ''
    draw()
  }
}
canvas.addEventListener(
  'wheel',
  (e) => {
    if (!e.deltaY) return
    if (!immersive() && !e.ctrlKey) return
    if (e.deltaY > 0 && z <= 1 && !e.ctrlKey) return
    e.preventDefault()
    const a = local(e)
    hover = trail = ''
    zoomTo(
      z *
        exp(-clamp(e.deltaY * (e.deltaMode ? 16 : 1) * (e.ctrlKey ? 0.009 : 0.00195), -0.42, 0.42)),
      a.x,
      a.y,
    )
  },
  { passive: false },
)
canvas.ondblclick = (e) => {
  if (!e.target.closest('[data-id],[data-road]')) {
    const a = local(e)
    zoomTo(z * 1.85, a.x, a.y, true)
  }
}
$('#plus').onclick = () => zoomTo(z * 1.6, sw / 2, sh / 2, true)
$('#minus').onclick = () => zoomTo(z / 1.6, sw / 2, sh / 2, true)
$('#home').onclick = home
canvas.onkeydown = (e) => {
  let dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
  if (dir) {
    const d = offset(dir[0] * 110, dir[1] * 100)
    fly(cx + d.x, cy + d.y, z, 175)
  } else if (e.key === 'Home' || e.key === '0') home()
  else if (['+', '=', '-'].includes(e.key))
    zoomTo(z * (e.key === '-' ? 0.7 : 1.43), sw / 2, sh / 2, true)
  else if (e.key === 'Enter') {
    let center = points
      .slice()
      .sort(
        (a, b) =>
          dist(atScreen(a), { x: sw / 2, y: sh / 2 }) - dist(atScreen(b), { x: sw / 2, y: sh / 2 }),
      )[0]
    if (center) select(center.id)
  } else return
  e.preventDefault()
}

// 点题字选读，点关系线对读两端。沿用普通页的出处、附表和旁证。
function excerpt(id) {
  const container = document.createElement('section')
  for (const el of n[id].entry.querySelectorAll('.excerpt,.source-link'))
    container.append(el.cloneNode(true))
  return container
}
function readNode() {
  out.hidden = !fixed
  detail.hidden = !(fixed || inspected)
  if (!fixed) return
  const { entry, title } = n[fixed]
  const h = document.createElement('h2')
  h.textContent = title
  const more = document.createElement('div')
  more.className = 'links'
  for (const el of entry.querySelectorAll('.supplement,.links a')) more.append(el.cloneNode(true))
  out.replaceChildren(h, ...excerpt(fixed).children, more)
  reader.scrollTop = 0
}
function present() {
  const story = $('#story'),
    r = segments.find((a) => a.id === inspected)
  story.hidden = !r
  detail.hidden = !(fixed || r)
  if (!r) {
    story.replaceChildren()
    return
  }
  const head = (id) => {
    const b = document.createElement('button')
    b.dataset.ref = id
    b.textContent = n[id].short
    b.append(n[id].entry.querySelector('.source-link svg').cloneNode(true))
    return b
  }
  const pair = document.createElement('div')
  pair.className = 'pair'
  pair.append(head(r.a), document.createElement('i'), head(r.b))
  const explanation = document.createElement('div'),
    why = document.createElement('p'),
    sources = document.createElement('div')
  explanation.className = 'explanation'
  why.textContent = r.why
  sources.className = 'evidence'
  sources.append(excerpt(r.a), excerpt(r.b))
  explanation.append(why, sources)
  story.replaceChildren(pair, explanation)
  reader.scrollTop = 0
}
function immersive() {
  return root.classList.contains('immersive')
}

// 常规页只让出一小段空间给原文开头，保持选点附近仍可见。
function revealExcerpt() {
  if (immersive() || detail.hidden) return
  const area = detail.getBoundingClientRect()
  const reveal = min(innerHeight * 0.27, 175)
  const scrollBy = area.top + reveal - innerHeight
  if (scrollBy > 0) window.scrollBy({ top: scrollBy, behavior: reduced() ? 'instant' : 'smooth' })
  else if (area.top < 0)
    window.scrollBy({ top: area.top - 20, behavior: reduced() ? 'instant' : 'smooth' })
}
let priorScroll = 0
function toggleMode(next) {
  if (next) priorScroll = window.scrollY
  if (!next && document.fullscreenElement) document.exitFullscreen().catch(() => {})
  root.classList.toggle('immersive', next)
  $('#mode').setAttribute('aria-pressed', next)
  $('#guide .desktop').textContent = next ? '滚轮缩放，拖动平移' : 'Ctrl + 滚轮缩放，拖动平移'
  if (!next) window.scrollTo({ top: priorScroll, behavior: 'instant' })
}
$('.miniature').append($('body>.mast .signature').cloneNode(true))
$('#mode').onclick = () => toggleMode(!immersive())
$('#night').onclick = () => {
  const theme = dark ? 'light' : 'dark'
  getDefaultStore().set(themeAtom, theme)
  changePageTheme(theme)
}
new MutationObserver(() => {
  if (dark === (root.dataset.theme === 'dark')) return
  color()
  art.innerHTML = artLayer()
  draw()
}).observe(root, { attributes: true, attributeFilter: ['data-theme'] })
$('#dismiss').onclick = () => {
  select('')
  canvas.focus({ preventScroll: true })
}
document.addEventListener('keydown', (e) => {
  if (
    e.key !== 'Escape' ||
    e.defaultPrevented ||
    document.fullscreenElement ||
    (!immersive() && !atlas.contains(e.target) && e.target !== document.body)
  )
    return
  if (!detail.hidden) $('#dismiss').click()
  else if (immersive()) {
    $('#mode').click()
    $('#mode').focus({ preventScroll: true })
  }
})
const full = $('#full')
full.hidden = !document.fullscreenEnabled || !root.requestFullscreen
full.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen()
    else await root.requestFullscreen()
  } catch {
    full.hidden = true
  }
}
document.addEventListener('fullscreenchange', () => {
  full.title = document.fullscreenElement ? '退出浏览器全屏' : '浏览器全屏'
  full.setAttribute('aria-label', full.title)
})

// 常规页提供可搜索的作品索引，也是键盘浏览和无脚本阅读的入口。
const search = $('#find-idea')
const origins = Array.from(years.querySelectorAll('.origin'))
const normalize = (text) => text.toLowerCase().replace(/\s/g, '')
function filterIndex() {
  const query = normalize(search.value)
  for (const origin of origins) {
    const matchesWork = normalize(origin.querySelector('h2').textContent).includes(query)
    const entries = origin.querySelectorAll('article')
    for (const entry of entries)
      entry.hidden =
        !matchesWork && !normalize(entry.textContent + ' ' + entry.dataset.short).includes(query)
    origin.hidden = !matchesWork && !origin.querySelector('article:not([hidden])')
  }
  $('#no-result').hidden = origins.some((o) => !o.hidden)
  $('#wander').disabled = !years.querySelector('article:not([hidden])')
}
search.oninput = filterIndex
$('#wander').onclick = () => {
  const ids = Object.keys(n).filter((id) => !n[id].entry.hidden)
  if (ids.length > 1 && ids.includes(fixed)) ids.splice(ids.indexOf(fixed), 1)
  if (ids.length) openIdea(ids[Math.floor(Math.random() * ids.length)])
}
function openIdea(id) {
  if (!immersive()) toggleMode(true)
  select(id)
}
atlas.addEventListener('click', (event) => {
  const link = event.target.closest('[data-ref]')
  if (
    !link ||
    event.defaultPrevented ||
    event.button ||
    event.ctrlKey ||
    event.metaKey ||
    event.shiftKey ||
    event.altKey
  )
    return
  event.preventDefault()
  if (years.contains(link)) openIdea(link.dataset.ref)
  else select(link.dataset.ref)
  if (event.detail === 0) reader.focus({ preventScroll: true })
})
function navigate() {
  const hash = location.hash.slice(1)
  if (hash === 'years' || hash.startsWith('work-')) {
    toggleMode(false)
    years.open = true
    search.value = ''
    filterIndex()
    const target = origins.find((el) => el.id === hash) ?? years
    target.scrollIntoView({ behavior: 'instant' })
  } else if (hash.startsWith('idea-') && n[hash.slice(5)]) openIdea(hash.slice(5))
  else if (hash === 'atlas') toggleMode(true)
}
window.addEventListener('hashchange', navigate)
if (Object.keys(n).length) {
  $('#spread').hidden = false
  $('.maptools').hidden = false
  $('.lookup').hidden = false
  toggleMode(true)
  resize()
  rebuild()
  const terrain = surveyTerrain(points, segments, W, H)
  openPlaces = terrain.openPlaces
  channels = terrain.channels
  waterPoints = channels.flat()
  color()
  art.innerHTML = artLayer()
  draw()
  navigate()
  new ResizeObserver(() => {
    const w = sw,
      h = sh,
      vertical = portrait
    resize()
    if (w === sw && h === sh && vertical === portrait) return
    lastPosition.clear()
    art.innerHTML = artLayer()
    draw()
  }).observe(canvas)
}
