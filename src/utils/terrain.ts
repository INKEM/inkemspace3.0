type Point = { x: number; y: number }
type Ridge = Point & { r: number; links: [Ridge, number][] }
type Peak = Point & { r: number; score: number }
type SampledEdge = { sample: (t: number) => Point }
type ChannelPoint = Point & { room: number }
const { min, max, round, floor, hypot, sqrt, abs, cos, sin } = Math,
  TAU = Math.PI * 2
const at = (a: Point, b: Point, t: number) => ({
  x: a.x + (b.x - a.x) * t,
  y: a.y + (b.y - a.y) * t,
})
const clamp = (v: number, l: number, h: number) => max(l, min(h, v))
const dist = (a: Point, b: Point) => hypot(a.x - b.x, a.y - b.y)
// 只按内容几何生成水道与山形，视野移动不改变它们的位置。
export function surveyTerrain(points: Point[], segments: SampledEdge[], W: number, H: number) {
  const S = 5,
    nx = W / S + 1,
    ny = H / S + 1,
    N = nx * ny
  const sites = [...points]
  for (let r of segments) for (let j = 1; j < 17; j++) sites.push(r.sample(j / 17))
  const D = new Float32Array(N).fill(180 * 180),
    id = new Int32Array(N).fill(-1)
  for (let [k, p] of sites.entries()) {
    for (let j = max(0, floor(p.y / S) - 36); j <= min(ny - 1, floor(p.y / S) + 36); j++) {
      const dy = (j * S - p.y) ** 2
      for (let i = max(0, floor(p.x / S) - 36); i <= min(nx - 1, floor(p.x / S) + 36); i++) {
        let u = j * nx + i,
          d = dy + (i * S - p.x) ** 2
        if (d < D[u]) {
          D[u] = d
          id[u] = k
        }
      }
    }
  }
  for (let k = 0; k < N; k++) D[k] = sqrt(D[k])
  const field = (x: number, y: number) =>
    D[clamp(round(y / S), 0, ny - 1) * nx + clamp(round(x / S), 0, nx - 1)]
  const rim = (x: number, y: number) => min(x - 54, W - 54 - x, y - 23, H - 23 - y)
  // 在两侧都能找到墨迹、且两侧距离接近的地方，抽取空白的中轴。
  const spine: Ridge[] = [],
    cells = new Map<number, Ridge>()
  for (let j = 4; j < ny - 4; j++)
    for (let i = 10; i < nx - 10; i++) {
      let u = j * nx + i,
        x = i * S,
        y = j * S,
        r = D[u],
        a = sites[id[u]]
      if (!a || r < 23 || r > 93) continue
      let best = 1
      for (let h of [-1, 1, -nx, nx, -nx - 1, nx - 1, nx + 1, -nx + 1]) {
        let b = sites[id[u + h]]
        if (b && a !== b)
          best = min(
            best,
            ((a.x - x) * (b.x - x) + (a.y - y) * (b.y - y)) / (r * max(1, dist({ x, y }, b))),
          )
      }
      if (best > -0.28) continue
      const p: Ridge = { x, y, r, links: [] }
      for (let dy = -3; dy <= 0; dy++)
        for (let dx = -3; dx <= 3; dx++) {
          const q = cells.get(u + dx + nx * dy)
          if (q && dist(p, q) < 16) {
            const l = dist(p, q) * (1 + abs(q.r - p.r) * 0.015)
            p.links.push([q, l])
            q.links.push([p, l])
          }
        }
      spine.push(p)
      cells.set(u, p)
    }
  // 在连续中轴中取长宽比高的路线。片状空地不接成长河。
  const choices: { route: Ridge[]; score: number }[] = []
  function trace(root: Ridge) {
    let todo = new Set([root]),
      length = new Map([[root, 0]]),
      prior = new Map<Ridge, Ridge>(),
      last = root
    while (todo.size) {
      let p = root,
        c = Infinity
      for (let q of todo)
        if (length.get(q)! < c) {
          c = length.get(q)!
          p = q
        }
      todo.delete(p)
      last = p
      for (let [q, d] of p.links) {
        if (c + d >= (length.get(q)! ?? Infinity)) continue
        prior.set(q, p)
        length.set(q, c + d)
        todo.add(q)
      }
    }
    const route: Ridge[] = []
    for (let p: Ridge | undefined = last; p; p = prior.get(p)) route.push(p)
    let span = dist(root, last),
      width = (route.reduce((t, p) => t + p.r, 0) * 2) / route.length
    if (span > 148 && span > 2.08 * width && length.get(last)! < span * 1.68)
      choices.push({ route, score: span * min(1, span / (width * 4)) })
    return last
  }
  const seen = new Set<Ridge>()
  for (let p of spine)
    if (!seen.has(p)) {
      const component = [p]
      seen.add(p)
      for (let v of component)
        for (let [q] of v.links)
          if (!seen.has(q)) {
            seen.add(q)
            component.push(q)
          }
      if (component.length < 18) continue
      trace(trace(component[0]))
      for (let i = 0; i < component.length; i += 37) trace(component[i])
    }
  const channels: ChannelPoint[][] = [],
    waterPoints: Point[] = []
  for (let candidate of choices.sort((a, b) => b.score - a.score)) {
    if (channels.length >= 3) break
    let line: Point[] = candidate.route
    if (waterPoints.some((p) => line.some((q) => dist(p, q) < 75))) continue
    line = line.map(({ x, y }) => ({ x, y }))
    for (let pass = 0; pass < 6; pass++)
      line = line.map((p, i) => {
        if (!i || i === line.length - 1) return p
        let q = at(p, at(line[i - 1], line[i + 1], 0.5), 0.55)
        return field(q.x, q.y) > 21 ? q : p
      })
    // 走廊通向图边时自然延伸，内部河段留出尖细的收笔。
    for (let j = 0; j < 2; j++) {
      let p = line[0],
        d = line[min(5, line.length - 1)]
      if (rim(p.x, p.y) < 115) {
        // 靠近外沿时按两岸的开阔程度调整弯向，避免沿末段画一根直线。
        const dir = Math.sign(field(p.x + 60, p.y) - field(p.x - 60, p.y)) || 1
        let w = dist(p, d) || 1
        for (let k = 1; k <= 18; k++) {
          let q = at(p, d, (-k * 8) / w)
          q.x += dir * k * k * 0.22
          if (field(q.x, q.y) < 20) break
          line.unshift(q)
          if (rim(q.x, q.y) < -6) break
        }
      }
      line.reverse()
    }
    channels.push(line.map((p) => ({ ...p, room: field(p.x, p.y) })))
    waterPoints.push(...line)
  }
  // 大片留白能在多个方向上容下完整的圆。以区域内最大空圆确定主峰与宽度。
  const pool: Peak[] = []
  for (let y = 65; y <= 555; y += 8)
    for (let x = 100; x < 1340; x += 8) {
      if (x > 1190 && y < 163) continue
      let r = min(field(x, y) - 10, rim(x, y))
      if (r < 38) continue
      for (let p of waterPoints) r = min(r, hypot(x - p.x, y - p.y) - 10)
      if (r < 38) continue
      let reach = 0
      for (let a = 0; a < 12; a++) {
        let dx = cos((a * TAU) / 12),
          dy = sin((a * TAU) / 12)
        let t = r
        while (
          t < r * 2.4 &&
          field(x + dx * t, y + dy * t) > r * 0.6 &&
          rim(x + dx * t, y + dy * t) > r * 0.44
        )
          t += 8
        reach += t
      }
      pool.push({ x, y, r, score: r + 0.021 * reach })
    }
  const openPlaces: Peak[] = []
  for (let p of pool.sort((a, b) => b.score - a.score)) {
    if (openPlaces.some((q) => dist(p, q) < max(107, 1.26 * (p.r + q.r)))) continue
    openPlaces.push(p)
    if (openPlaces.length >= 22) break
  }
  return { openPlaces, channels }
}
