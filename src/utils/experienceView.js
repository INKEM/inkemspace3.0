import { drawChart, zoomFrame, projectX } from './experienceChart.js'
const root = document.getElementById('journey')
const get = (s) => root.querySelector(s)
const list = (s) => [...root.querySelectorAll(s)]
const { events, threads, epochs } = JSON.parse(root.dataset.records)
const item = (id) => events.find((e) => e.id === id)
const thread = (id) => threads.find((t) => t.id === id)
const annals = get('#annals'),
  rail = get('#railway'),
  chart = get('#weave'),
  select = get('select')
const entry = (id) => get('#episodes #' + id)
const caption = (id) => entry(id).querySelector('h2').textContent
const pressed = (s, key, val) =>
  list(s).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset[key] === val)))
const initial = events[0].id
let era = '',
  filter = '',
  mode = 'lines',
  current = initial
const collection = () =>
  filter ? thread(filter).sequence.map(item) : events.filter((e) => !era || e.epoch === era)
const tone = (k) => 'var(--' + k + ')'
const move = (el) => {
  const x = Number(el.dataset.x)
  rail.scrollTo({ left: x - rail.clientWidth * 0.5, behavior: 'instant' })
}
const controls = get('.axis-zoom')
const reset = get('[data-zoom=reset]')
let diagram,
  frame,
  pending,
  request = 0
function updateScale() {
  reset.textContent = Math.round((frame.width / frame.base) * 100) + '%'
  get('[data-zoom=in]').disabled = frame.width >= frame.base * 4
  get('[data-zoom=out]').disabled = frame.width <= rail.clientWidth
}
function paint() {
  request = 0
  frame = pending
  pending = null
  diagram.render(frame.width)
  rail.scrollLeft = frame.left
  updateScale()
}
function zoom(action, anchor = rail.clientWidth / 2) {
  if (!diagram || mode !== 'lines') return
  const before = pending || { ...frame, left: rail.scrollLeft }
  const target =
    action === 'reset' ? before.base : action === 'fit' ? rail.clientWidth : before.width * action
  const after = zoomFrame(before, rail.clientWidth, target, anchor)
  if (action === 'reset') {
    const selected = get('.knot[aria-pressed=true]')
    after.left =
      projectX(Number(selected.dataset.x), frame.width, frame.base) - rail.clientWidth / 2
  } else if (after.width === before.width) return false
  pending = after
  if (!request) request = requestAnimationFrame(paint)
  return true
}
function cancelZoom() {
  cancelAnimationFrame(request)
  request = 0
  pending = null
}
function chartView(keepPosition = false) {
  if (mode !== 'lines' || !rail.clientWidth) return
  cancelZoom()
  const items = collection()
  const scope = era + '/' + filter
  const same = diagram?.scope === scope
  const viewport = rail.clientWidth
  // 改变窗口宽度时保留视野；如果选中项原来在视野内，保持它在窗口中的相对位置。
  const left = rail.scrollLeft
  const previous = Number(get('.knot[aria-pressed=true]')?.dataset.x)
  const visible = same && previous >= left && previous <= left + diagram.viewport
  const ratio = same ? frame.width / frame.base : 1
  // 全程首次打开时横轴收进一屏，后续点选经历时保留读者调整的比例。
  const fitted = same
    ? frame.width === diagram.viewport && frame.width < frame.base
    : !era && !filter
  const { base, render } = drawChart(
    chart,
    items,
    filter ? [thread(filter)] : threads,
    epochs,
    current,
    filter,
    !era && new Set(items.map((e) => e.epoch)).size > 1,
  )
  const width = fitted ? viewport : Math.max(viewport, Math.round(base * ratio))
  if (width !== base) render(width)
  if (same && keepPosition) {
    const anchor = visible ? previous : left + diagram.viewport / 2
    rail.scrollLeft =
      projectX(anchor, frame.width, width) - ((anchor - left) * viewport) / diagram.viewport
  } else move(get('.knot[aria-pressed=true]'))
  diagram = { scope, render, viewport, height: rail.clientHeight }
  frame = { base, width, left: rail.scrollLeft }
  updateScale()
}
const actions = { in: 1.3, out: 1 / 1.3, reset: 'reset', fit: 'fit' }
controls.addEventListener('click', (e) => {
  const button = e.target.closest('button')
  if (button) zoom(actions[button.dataset.zoom])
})
rail.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return
  const action = { '+': 'in', '=': 'in', '-': 'out', 0: 'reset', Home: 'fit' }[e.key]
  if (!action) return
  e.preventDefault()
  zoom(actions[action])
})
// 保留触控板横向滑动、Shift 平移和浏览器自己的页面缩放。到达边界后允许继续滚动页面。
rail.addEventListener(
  'wheel',
  (e) => {
    if (
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      e.shiftKey ||
      !e.deltaY ||
      Math.abs(e.deltaX) > Math.abs(e.deltaY) ||
      !e.cancelable
    )
      return
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? rail.clientHeight : 1
    const delta = Math.max(-0.38, Math.min(0.38, e.deltaY * unit * 0.0023))
    const pointer = e.clientX - rail.getBoundingClientRect().left
    if (zoom(Math.exp(-delta), pointer) || pending) e.preventDefault()
  },
  { passive: false },
)
function showRoutes(items) {
  const paths = threads.filter((t) => items.some((e) => e.paths.includes(t.id)))
  const zone = get('.routes')
  zone.replaceChildren()
  const add = (id, title) => {
    const b = document.createElement('button')
    b.dataset.path = id
    if (id) b.style.setProperty('--color', tone(id))
    b.textContent = title
    zone.append(b)
  }
  if (filter) add('', '回到这一段')
  for (const t of paths) add(t.id, t.name)
  pressed('.routes button', 'path', filter)
}
function related() {
  const e = item(current),
    container = get('#related-events')
  container.replaceChildren()
  const title = document.createElement('h3')
  title.textContent = e.paths.length ? '沿线读' : '同一时期'
  container.append(title)
  const shown = new Set()
  const link = (id, k = '', step = 0) => {
    if (!id || shown.has(id)) return
    shown.add(id)
    const b = document.createElement('button'),
      tag = document.createElement('span'),
      name = document.createElement('b')
    b.dataset.event = id
    const path = thread(k)
    tag.textContent =
      path?.name ||
      (item(id).epoch === e.epoch ? '同一时期' : e.epoch === 'school' ? '后来写到' : '回想起')
    if (k) {
      tag.style.setProperty('--color', tone(k))
      b.dataset.via = k
    }
    name.textContent = caption(id)
    const arrow = get('.stepper svg').cloneNode(true)
    if (step === -1) arrow.classList.add('back')
    b.append(tag, arrow, name)
    container.append(b)
  }
  const paths = e.paths.slice().sort((a, b) => Number(b === filter) - Number(a === filter))
  for (const key of paths) {
    const ids = thread(key).sequence,
      i = ids.indexOf(e.id)
    link(ids[i - 1], key, -1)
    link(ids[i + 1], key, 1)
  }
  for (const id of e.also || []) link(id)
  if (!shown.size) {
    const others = events.filter((u) => u.epoch === e.epoch),
      index = others.indexOf(e)
    link(others[index - 1]?.id)
    link(others[index + 1]?.id)
  }
}
function refresh(keepPosition = false) {
  const items = collection(),
    idx = items.indexOf(item(current)),
    isList = mode === 'years'
  select.value = filter
  pressed('[data-mode]', 'mode', mode)
  pressed('[data-era]', 'era', era)
  const tab = get('.eras [aria-pressed=true]')
  if (tab) {
    const track = tab.parentElement
    track.scrollLeft +=
      tab.getBoundingClientRect().left -
      track.getBoundingClientRect().left -
      (track.clientWidth - tab.offsetWidth) / 2
  }
  get('.journey-frame').hidden = get('.journey-key').hidden = isList
  if (isList) cancelZoom()
  controls.hidden = isList
  annals.hidden = !isList
  list('#episodes article').forEach((a) => (a.hidden = a.id !== current))
  list('[data-step]').forEach((b) => (b.disabled = !items[idx + Number(b.dataset.step)]))
  list('#annals [data-event]').forEach((a) => {
    a.hidden = !items.includes(item(a.dataset.event))
    a.setAttribute('aria-current', a.dataset.event === current ? 'true' : 'false')
  })
  for (const s of list('#annals section')) s.hidden = !s.querySelector('a:not([hidden])')
  showRoutes(items)
  related()
  if (isList) {
    const node = get('#annals [aria-current=true]')
    if (node)
      annals.scrollTop +=
        node.getBoundingClientRect().top -
        annals.getBoundingClientRect().top -
        annals.clientHeight * 0.4
  } else chartView(keepPosition)
}
function switchEvent(id) {
  const e = item(id)
  if (!e) return
  if (filter && !e.paths.includes(filter)) {
    filter = ''
    era = e.epoch
  }
  if (era && era !== e.epoch) era = e.epoch
  current = id
}
function along(id) {
  filter = id
  era = id ? '' : item(current).epoch
  if (id && !item(current).paths.includes(id)) current = thread(id).sequence[0]
}
function save() {
  const address = '#' + current
  const state = { era, filter, mode, current }
  if (location.hash === address) history.replaceState(state, '', address)
  else history.pushState(state, '', address)
}
function sync() {
  const id = location.hash.slice(1)
  const saved = history.state
  if (saved?.current === id && item(id)) {
    current = id
    filter = thread(saved.filter)?.id || ''
    mode = saved.mode === 'years' ? 'years' : 'lines'
    era = saved.era === '' ? '' : item(id).epoch
    if (!collection().includes(item(id))) filter = ''
  } else {
    const linked = item(id)
    current = linked?.id ?? initial
    era = linked?.epoch ?? ''
    if (!linked) diagram = undefined
    filter = ''
    mode = 'lines'
  }
  refresh()
}
select.onchange = () => {
  along(select.value)
  refresh()
  save()
}
root.addEventListener('click', (ev) => {
  const b = ev.target.closest('[data-mode],[data-event],[data-path],[data-step],[data-era]')
  if (!b || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return
  ev.preventDefault()
  const d = b.dataset
  const fromChart = b.closest('#weave'),
    fromDetail = b.closest('#related-events')
  if (d.mode) mode = d.mode
  if (d.era !== undefined) {
    filter = ''
    era = d.era
    if (era) current = epochs.find((g) => g.id === era).start
    else diagram = undefined
  }
  if (d.path !== undefined) along(d.path === filter ? '' : d.path)
  if (d.event) {
    if (d.via && filter && d.via !== filter) along(d.via)
    switchEvent(d.event)
  }
  if (d.step) {
    const items = collection()
    const target = items[items.indexOf(item(current)) + Number(d.step)]
    if (target) switchEvent(target.id)
  }
  refresh(Boolean(fromChart))
  save()
  if (fromDetail && get('#read-space').getBoundingClientRect().top < 0)
    get('#read-space').scrollIntoView({ block: 'start', behavior: 'instant' })
  if (ev.detail === 0) {
    const next = fromChart
      ? get('.knot[aria-pressed=true]')
      : fromDetail
        ? get('.stepper button:enabled')
        : d.path !== undefined
          ? get('.routes [aria-pressed=true]') || select
          : null
    next?.focus({ preventScroll: true })
  }
})
window.addEventListener('popstate', sync)
window.addEventListener('hashchange', sync)
new ResizeObserver(() => {
  if (diagram?.viewport !== rail.clientWidth || diagram?.height !== rail.clientHeight)
    chartView(true)
}).observe(rail)
rail.addEventListener('focusin', (ev) => {
  if (ev.target.matches('.knot:focus-visible')) move(ev.target)
})
let drag = null
rail.addEventListener('pointerdown', (e) => {
  if (e.pointerType === 'mouse' && e.button === 0 && rail.scrollWidth > rail.clientWidth)
    drag = { x: e.clientX, left: rail.scrollLeft }
})
rail.addEventListener('pointermove', (e) => {
  if (!drag || !e.buttons) return
  const dx = e.clientX - drag.x
  if (Math.abs(dx) > 5) rail.setPointerCapture(e.pointerId)
  if (rail.hasPointerCapture(e.pointerId)) rail.scrollLeft = drag.left - dx
})
for (const s of ['pointerup', 'pointercancel'])
  window.addEventListener(s, () => {
    drag = null
  })
for (const e of ['.journey-bar', '.stepper', '#related-events']) get(e).hidden = false
root.classList.add('ready')
sync()
