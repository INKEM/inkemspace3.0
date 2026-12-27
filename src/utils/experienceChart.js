// 日期只决定分栏，列宽取决于内容。孤立事件也入图，不臆造线索来填空。
const tone = (id) => 'var(--' + id + ',var(--sub))'
const safe = (s) =>
  String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;')
const drawLine = (d, c, width = 1, extra = '') =>
  '<path d="' + d + '" stroke="' + c + '" stroke-width="' + width + '" ' + extra + '/>'
const label = (x, y, title, size = 16, color = 'var(--ink)') =>
  '<text x="' +
  x +
  '" y="' +
  y +
  '" fill="' +
  color +
  '" font-size="' +
  size +
  '" text-anchor="middle" stroke="none">' +
  safe(title) +
  '</text>'
const circle = (x, y, r, fill, color = 'none', width = 1) =>
  '<circle cx="' +
  x +
  '" cy="' +
  y +
  '" r="' +
  r +
  '" fill="' +
  fill +
  '" stroke="' +
  color +
  '" stroke-width="' +
  width +
  '"/>'

function arrange(events, threads, W, H, solo, all) {
  const bands = []
  for (const e of events) {
    const key = all ? e.epoch : e.label
    let band = bands.at(-1)
    if (!band || band.key !== key) {
      band = { key, items: [] }
      bands.push(band)
    }
    band.items.push(e)
  }
  const total = events.length + bands.length * 0.7
  const groups = threads.filter((t) => events.filter((e) => e.paths.includes(t.id)).length >= 2)
  const nodes = []
  let cursor = 20
  for (const band of bands) {
    const width = ((W - 40) * (band.items.length + 0.7)) / total
    band.start = cursor
    band.x = cursor + width / 2
    band.items.forEach((e, i) => {
      const x = cursor + (width * (i + 0.68)) / (band.items.length + 0.36)
      const lanes = groups
        .map((t, j) => (e.paths.includes(t.id) ? (j + 1) / (groups.length + 1) : 0))
        .filter(Boolean)
      const centre = solo
        ? 0.5
        : lanes.length
          ? lanes.reduce((a, b) => a + b, 0) / lanes.length
          : e.paths.length
            ? 0.5
            : 0.845
      const phase = solo ? (x / W) * 8.8 : x / 142 + (lanes[0] || 0) * 8
      const target = 52 + (H - 90) * (centre + Math.sin(phase) * (solo ? 0.23 : 0.079))
      nodes.push({ ...e, x, y: target, target })
    })
    cursor += width
  }
  const points = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const segments = []
  for (const t of groups) {
    for (let i = 1; i < t.sequence.length; i++) {
      const a = points[t.sequence[i - 1]],
        b = points[t.sequence[i]]
      if (!a || !b) continue
      const gap = t.breaks?.[a.id]
      const recall = t.intervals?.includes(a.id)
      segments.push({ a, b, gap, recall, id: t.id })
    }
  }
  for (let k = 0; k < 28; k++) {
    for (const n of nodes) n.y += (n.target - n.y) * 0.36
    for (const { a, b, gap } of segments) {
      if (gap) {
        a.y = b.y = (a.y + b.y) / 2
        continue
      }
      const move = (b.y - a.y) * 0.047
      a.y += move
      b.y -= move
    }
    for (const a of nodes)
      for (const b of nodes) {
        if (a.x >= b.x || b.x - a.x > 145) continue
        const need = (b.x - a.x < 92 ? 71 : 47) - Math.abs(a.y - b.y)
        if (need > 0) {
          const move = need * 0.52 * (a.y >= b.y ? 1 : -1)
          a.y += move
          b.y -= move
        }
      }
    for (const n of nodes) n.y = Math.max(93, Math.min(H - 52, n.y))
  }
  // 多条线落在同一点时，让它们从不同方向接近，以免线条在到达节点前合为一条。
  for (const node of nodes) {
    const arrivals = segments.filter((s) => s.b === node).sort((u, v) => u.a.y - v.a.y)
    const departures = segments.filter((s) => s.a === node).sort((u, v) => u.b.y - v.b.y)
    const fan = (items, end) =>
      items.forEach((s, i) => {
        const spread = Math.min(32, (s.b.x - s.a.x) * 0.18)
        s[end] = (i - (items.length - 1) / 2) * spread
      })
    fan(arrivals, 'inset')
    fan(departures, 'outset')
  }
  return { nodes, bands, segments }
}
function placeTitle(p, sz, boxes, links, W, H) {
  const w = p.short.length * sz * 1.04 + 9,
    h = sz + 12
  let best
  const prefer = p.y > H * 0.77 ? -1 : p.y < H * 0.28 ? 1 : p.paths[0] === 'play' ? -1 : 1
  for (const side of [prefer, -prefer])
    for (const d of [30, 51, 74, 97, 120, 143, 166, 192, 218, 243])
      for (const shift of [0, 0.34, -0.34, 0.46, -0.46, 0.68, -0.68, 1, -1]) {
        const x = Math.max(12 + w / 2, Math.min(W - 12 - w / 2, p.x + w * shift)),
          y = p.y + side * d
        if (y < 51 + h / 2 || y > H - 10 - h / 2) continue
        let cost = d + Math.abs(x - p.x) * 0.51 + (side === prefer ? 0 : 9)
        if (best && cost >= best.cost) continue
        if (
          boxes.some(
            (box) => Math.abs(box.x - x) < (box.w + w) / 2 && Math.abs(box.y - y) < (box.h + h) / 2,
          )
        )
          continue
        for (const [u, v] of links)
          if (Math.abs(x - u) < w / 2 && Math.abs(y - v) < h / 2) cost += 25
        if (!best || cost < best.cost) best = { x, y, w, h, side, cost }
      }
  return best || { x: p.x, y: p.y - 30, w, h, side: -1 }
}

// 两端各留 20px。节点、日期、指针和窗口中心使用同一个横轴坐标系。
export function projectX(x, from, to) {
  return 20 + ((x - 20) * (to - 40)) / (from - 40)
}

export function zoomFrame(frame, viewport, nextWidth, anchor) {
  const width = Math.max(viewport, Math.min(frame.base * 4, Math.round(nextWidth)))
  const left = projectX(frame.left + anchor, frame.width, width) - anchor
  return { base: frame.base, width, left: Math.max(0, Math.min(width - viewport, left)) }
}

export function drawChart(chart, events, threads, epochs, selected, filter, all) {
  const base = Math.max(
    chart.parentElement.clientWidth,
    670,
    events.length * (filter ? 123 : 83) + 64,
  )
  const H = chart.clientHeight
  // 在原比例下解一次布局。滚轮只重投影横坐标，题字与标记保持原有字形和比例。
  const { nodes, bands, segments } = arrange(events, threads, base, H, filter, all)
  const size = base > 1160 ? 17 : 16
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('aria-hidden', 'true')
  chart.replaceChildren(svg)
  for (const p of nodes) {
    p.originalX = p.x
    const button = document.createElement('button')
    button.className = 'knot'
    button.dataset.event = p.id
    button.setAttribute('aria-label', p.short + '，' + p.when)
    button.setAttribute('aria-pressed', String(p.id === selected))
    button.title = p.when
    button.style.fontSize = size + 'px'
    button.textContent = p.short
    chart.append(button)
    p.button = button
  }
  const order = [...nodes].sort((a, b) => b.paths.length - a.paths.length || a.x - b.x)
  const focus = nodes.find((p) => p.id === selected) || nodes[0]
  const priority = [focus, ...order.filter((p) => p !== focus)]
  function render(W) {
    chart.style.width = W + 'px'
    const project = (x) => projectX(x, base, W)
    const density = (W - 40) / nodes.length
    for (const p of nodes) p.x = project(p.originalX)
    const emphasized = filter || events.find((e) => e.id === selected)?.paths[0]
    let ink = drawLine('M20 46H' + (W - 20), 'var(--rule)')
    const boxes = nodes.map((n) => ({ x: n.x, y: n.y, w: n.kind === 'period' ? 38 : 24, h: 24 })),
      links = []
    let last = -Infinity
    for (const [i, b] of bands.entries()) {
      const caption = all ? epochs.find((e) => e.id === b.key).title : b.key
      const x = project(b.x)
      const font = W < 520 ? 13 : 16
      const text =
        all && W < 520
          ? caption.replace(/^20(\d\d) · /, '$1·').replace('求学往事', '求学')
          : caption
      const half = Array.from(text).reduce(
        (w, ch) => w + ((/[0-9· ]/.test(ch) ? 0.57 : 1) * font) / 2,
        0,
      )
      if (x - half > last + 6 && x >= half && x + half <= W) {
        ink += label(x, 31, text, font)
        last = x + half
      }
      ink += drawLine('M' + x + ' 40v6', 'var(--rule)')
      if (i && all) ink += drawLine('M' + project(b.start) + ' 18V' + (H - 16), 'var(--grid)')
    }
    for (const s of segments) {
      const { a, b, gap, recall, id } = s,
        c = tone(id)
      const other = segments.find((z) => z !== s && a === z.a && b === z.b)
      const start = other ? (id < other.id ? -43 : 43) : s.outset
      const end = other ? start : s.inset
      if (gap) {
        const x = (a.x + b.x) / 2,
          y = (a.y + b.y) / 2
        const l = Math.min(49, (b.x - a.x) * 0.33)
        if (l < 34) {
          if (l > 8) ink += drawLine('M' + (x - 5) + ' ' + (y + 4) + 'l4 -8m2 8l4 -8', c, 1.45)
          continue
        }
        const dash = (u) => 'M' + u + ' ' + y + 'm-6 4l4 -8m2 8l4 -8'
        ink += drawLine(
          'M' +
            a.x +
            ' ' +
            a.y +
            'L' +
            (x - l) +
            ' ' +
            y +
            'M' +
            (x + l) +
            ' ' +
            y +
            'L' +
            b.x +
            ' ' +
            b.y +
            dash(x - l) +
            dash(x + l),
          c,
          1.45,
        )
        ink += label(x, y + 5, gap, l < 48 ? 12 : 14, c)
        boxes.push({ x, y, w: l * 2 + 12, h: 21 })
        continue
      }
      const dx = (b.x - a.x) * 0.4
      const d =
        'M' +
        a.x +
        ' ' +
        a.y +
        'C' +
        (a.x + dx) +
        ' ' +
        (a.y + start) +
        ' ' +
        (b.x - dx) +
        ' ' +
        (b.y + end) +
        ' ' +
        b.x +
        ' ' +
        b.y
      ink +=
        drawLine(d, 'var(--paper)', 6) +
        drawLine(
          d,
          c,
          recall ? 1.5 : id === emphasized ? 3 : 2.15,
          recall ? 'stroke-dasharray="2 6"' : '',
        )
      if (W === base)
        for (let i = 1; i < 32; i++) {
          const t = i / 32,
            q = 1 - t
          links.push([
            a.x + (b.x - a.x) * (t ** 3 + 3 * t * q * (0.4 * q + 0.6 * t)),
            a.y + (b.y - a.y) * (3 * q * t * t + t ** 3) + (q * start + t * end) * 3 * t * q,
          ])
        }
    }

    let pins = '',
      marks = ''
    // 原比例下确定题字的方向和偏移。缩小时优先留出交点和选中项附近的空白。
    const titles = []
    for (const p of W < base ? priority : order) {
      const { x, y, id, paths, kind } = p,
        on = id === selected
      const c = on ? 'var(--red)' : tone(filter || paths[0] || 'sub')
      const dot = on ? 'var(--red)' : 'var(--paper)'
      let mark =
        density < 34 && !on
          ? circle(
              x,
              y,
              density < 13 ? 2.4 : 3.4,
              paths.length > 1 ? 'var(--ink)' : 'var(--paper)',
              c,
              1.5,
            )
          : kind === 'period'
            ? '<rect x="' +
              (x - 13) +
              '" y="' +
              (y - 4) +
              '" height="8" width="26" rx="4" fill="' +
              dot +
              '" stroke="' +
              c +
              '" stroke-width="1.8"/>'
            : kind === 'relative'
              ? '<path d="M' +
                x +
                ' ' +
                (y - 6) +
                'l6 6-6 6-6-6Z" fill="' +
                dot +
                '" stroke="' +
                c +
                '" stroke-width="1.9"/>'
              : circle(x, y, 5.2, dot, c, 2)
      if (paths.length > 1 && (density >= 34 || on)) {
        mark += circle(x, y, 7.6, 'var(--paper)')
        paths.forEach((t, i) => {
          mark +=
            '<circle cx="' +
            x +
            '" cy="' +
            y +
            '" r="7" stroke="' +
            tone(t) +
            '" stroke-width="2.5" pathLength="100" stroke-dasharray="' +
            100 / paths.length +
            ' 100" transform="rotate(' +
            ((i * 360) / paths.length + 15) +
            ' ' +
            x +
            ' ' +
            y +
            ')"/>'
        })
        mark += circle(x, y, 3.1, on ? 'var(--red)' : 'var(--ink)')
      }
      if (on) mark += circle(x, y, kind === 'period' ? 16 : 13, 'none', 'var(--red)')
      marks +=
        mark +
        '<circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="' +
        Math.max(6, Math.min(16, density * 0.42)) +
        '" fill="transparent" data-event="' +
        id +
        '"><title>' +
        safe(p.when + ' · ' + p.short) +
        '</title></circle>'
      if (W === base) p.caption = placeTitle(p, size, boxes, links, W, H)
      const b = { ...p.caption }
      b.x = Math.max(12 + b.w / 2, Math.min(W - 12 - b.w / 2, x + b.x - p.originalX))
      const crowded =
        W < base &&
        !on &&
        (titles.some(
          (t) => Math.abs(t.x - b.x) < (t.w + b.w) / 2 + 8 && Math.abs(t.y - b.y) < b.h + 4,
        ) ||
          titles.some((t) => Math.abs(t.nodeX - x) < Math.max(55, (base / W) * 33)) ||
          boxes.some(
            (t) => Math.abs(t.x - b.x) < (t.w + b.w) / 2 && Math.abs(t.y - b.y) < (t.h + b.h) / 2,
          ))
      p.button.dataset.x = x
      p.button.style.left = b.x + 'px'
      p.button.style.top = b.y + 'px'
      p.button.classList.toggle('quiet', crowded)
      if (crowded) continue
      titles.push({ ...b, nodeX: x })
      if (W === base) boxes.push(b)
      if (Math.abs(b.y - y) > 35 || Math.abs(b.x - x) > b.w * 0.4)
        pins += drawLine(
          'M' + x + ' ' + (y + b.side * 11) + 'L' + b.x + ' ' + (b.y - b.side * b.h * 0.46),
          'var(--pin)',
          0.9,
        )
    }
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H)
    svg.innerHTML = ink + pins + marks
  }
  render(base)
  return { base, render }
}
