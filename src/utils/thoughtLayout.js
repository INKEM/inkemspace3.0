const { sqrt, hypot, cos, sin, min, max } = Math
// 按稳定标识产生确定的起点，同一次发布不会因构建机器变化而随机换位。
function hash(s) {
  let a = 2166136261
  for (let c of s) a = Math.imul(a ^ c.charCodeAt(0), 16777619)
  return (a >>> 0) / 4294967296
}
function sign(a, b, c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}
function solve(list, prior, seed, links) {
  let ids = new Set(list),
    q = {},
    all = [],
    edges = [],
    S = sqrt(50 / max(28, list.length)),
    R = 80 * S
  for (let k of list)
    all.push((q[k] = { k, x: 0, y: 0, u: 0, v: 0, adj: new Set(), ready: false, old: prior[k] }))
  for (let [a, b] of links)
    if (ids.has(a) && ids.has(b)) {
      q[a].adj.add(q[b])
      q[b].adj.add(q[a])
      edges.push([q[a], q[b]])
    }
  const order = all
    .slice()
    .sort((a, b) => Number(!!b.old) - Number(!!a.old) || hash(a.k + seed) - hash(b.k + seed))
  for (let p of order) {
    if (p.old) {
      let r = seed < 6 ? 0 : seed < 15 ? 61 : 123
      p.x = p.old[0] + (hash('x' + p.k + '/' + seed) - 0.5) * r
      p.y = p.old[1] + (hash('y' + p.k + '/' + seed) - 0.5) * r
    } else {
      let close = [...p.adj].filter((o) => o.ready)
      let x = 0,
        y = 0,
        best = -Infinity
      for (let i = 0; i < 10; i++) {
        let k = p.k + '/' + seed + '-' + i,
          a = hash(k) * 6.2832
        let X = close.length ? close[0].x + cos(a) * R : 70 + hash(k + 'x') * 1030
        let Y = close.length ? close[0].y + sin(a) * R : 52 + hash(k + 'y') * 446
        let score = Math.min(130, X * 2, (1176 - X) * 2, Y * 2, (550 - Y) * 2)
        for (let t of all) if (t.ready) score = min(score, hypot(X - t.x, Y - t.y))
        if (score > best) {
          x = X
          y = Y
          best = score
        }
      }
      p.x = x
      p.y = y
    }
    p.ready = true
  }
  const pairs = []
  for (let a of all) {
    let d = new Map([[a, 0]])
    for (let [u, l] of d) for (let v of u.adj) if (!d.has(v)) d.set(v, l + 1)
    for (let b of all)
      if (a.k < b.k) {
        let r = d.get(b) || 0
        pairs.push([a, b, r, r ? R * r ** 0.84 : 0])
      }
  }
  // 相邻点靠拢，未连通的点留出间隔。对穿过其他节点的边施加侧向推力。
  const it = 240
  for (let t = 0; t < it; t++) {
    let gain = (1 - t / it) ** 0.65
    for (let p of all) {
      p.fx = (588 - p.x) * 0.0036
      p.fy = (275 - p.y) * 0.005
      if (p.old) {
        p.fx += (p.old[0] - p.x) * 0.017
        p.fy += (p.old[1] - p.y) * 0.017
      }
    }
    for (let [a, b, level, D] of pairs) {
      let x = a.x - b.x,
        y = a.y - b.y,
        r = sqrt(x * x + y * y) + 0.01
      let f = (min(18, (1.45 * R * R) / (r * r)) + max(0, (level ? 1.04 : 1.55) * R - r) * 0.2) / r
      if (level > 1) f += ((D - r) * 0.035) / (r * level)
      a.fx += x * f
      b.fx -= x * f
      a.fy += y * f
      b.fy -= y * f
    }
    for (let [a, b] of edges) {
      let x = b.x - a.x,
        y = b.y - a.y,
        r = sqrt(x * x + y * y) + 0.01,
        f = ((r - 0.92 * R) * 0.3) / r
      a.fx += x * f
      b.fx -= x * f
      a.fy += y * f
      b.fy -= y * f
      if (t < 55) continue
      for (let z of all)
        if (z !== a && z !== b) {
          let t = ((z.x - a.x) * x + (z.y - a.y) * y) / (r * r)
          if (t < 0.1 || t > 0.9) continue
          let dx = z.x - a.x - x * t,
            dy = z.y - a.y - y * t,
            d = sqrt(dx * dx + dy * dy) + 0.0001
          if (d > R * 0.55) continue
          let h = ((R * 0.55 - d) * 0.18) / d
          z.fx += dx * h
          z.fy += dy * h
          a.fx -= dx * h * (1 - t)
          a.fy -= dy * h * (1 - t)
          b.fx -= dx * h * t
          b.fy -= dy * h * t
        }
    }
    for (let p of all) {
      let { x, y } = p
      p.fx += (max(0, 62 - x) - max(0, x - 1114)) * 0.41
      p.fy += (max(0, 52 - y) - max(0, y - 498)) * 0.41
      let h = min(0.44, (13 * gain) / (hypot(p.fx, p.fy) + 0.001))
      p.u = (p.u + p.fx * h) * 0.67
      p.v = (p.v + p.fy * h) * 0.67
      p.x = max(32, min(1144, x + p.u))
      p.y = max(32, min(518, y + p.v))
    }
  }
  let cost = 0,
    cross = 0
  for (let [a, b] of edges) {
    cost += (hypot(a.x - b.x, a.y - b.y) / R - 1) ** 2
    for (let [c, d] of edges)
      if (sign(a, b, c) * sign(a, b, d) < 0 && sign(c, d, a) * sign(c, d, b) < 0) cross++
  }
  for (let a of all) {
    if (a.old) {
      let m = hypot(a.x - a.old[0], a.y - a.old[1])
      cost += 0.28 * (m / R) ** 2
    }
    for (let b of all) if (a !== b) cost += max(0, 1 - hypot(a.x - b.x, a.y - b.y) / R) ** 2 * 1.3
  }
  return {
    cost: cost + 26 * cross,
    cross,
    P: Object.fromEntries(all.map((a) => [a.k, [+a.x.toFixed(2), +a.y.toFixed(2)]])),
  }
}

// 按作品发表顺序加入节点。只用图距离、留白、线段交叉和旧位置计算代价。
// 每个版本只保留最优的一组坐标，浏览器无需重跑迭代。
export function arrangeThoughts(ideas, works, trails) {
  const ids = new Set(ideas.map((i) => i.id))
  if (ids.size !== ideas.length || [...ids].some((id) => !/^[-a-zA-Z0-9]+$/.test(id)))
    throw new Error('思想节点标识重复或包含不支持的字符')
  const edges = trails.filter(([a, b]) => ids.has(a) && ids.has(b))
  let positions = {}
  const list = []
  const ordered = works
    .slice()
    .sort((a, b) => a.date.localeCompare(b.date) || Number(a.serial) - Number(b.serial))
  for (const work of ordered) {
    const additions = ideas.filter((i) => i.work === work)
    if (!additions.length) continue
    list.push(...additions.map((i) => i.id))
    list.sort()
    let best
    for (let seed = 0; seed < 110; seed++) {
      const trial = solve(list, positions, seed, edges)
      if (!best || trial.cost < best.cost) best = trial
      if (seed >= 12 && best.cross === 0) break
    }
    positions = best.P
  }
  return { positions, edges }
}
